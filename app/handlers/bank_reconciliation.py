import base64
import csv
import datetime
import io
import re

from app.clients.tripletex import TripletexAPIError
from app.handlers.base import BaseHandler
from app.logging_utils import get_logger
from app.utils.money import normalize_amount

logger = get_logger(__name__)

SKIP_DESCRIPTION_TOKENS = (
    "bankgebyr",
    "skattetrekk",
    "renteinntekter",
    "rent",
    "interest",
    "fee",
    "gebyr",
)


def _clean_party_name(value: str) -> str:
    cleaned = re.split(r"\s*/\s*(?:faktura|invoice)\b", str(value or ""), flags=re.IGNORECASE)[0]
    return cleaned.strip(" \t\r\n.,;:")


class BankReconciliationHandler(BaseHandler):
    def _read_statement_rows(self) -> list[dict]:
        rows: list[dict] = []
        for file in self.task.files or []:
            if "csv" not in str(getattr(file, "mime_type", "")).lower():
                continue
            content_bytes = base64.b64decode(file.content_base64)
            text = content_bytes.decode("utf-8", errors="ignore")
            first_line = text.partition("\n")[0]
            delimiter = ";" if first_line.count(";") >= first_line.count(",") else ","
            reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
            for row in reader:
                date = (row.get("Dato") or row.get("Date") or row.get("Bokforingsdato") or "").strip()
                description = (row.get("Forklaring") or row.get("Description") or row.get("Tekst") or row.get("Details") or "").strip()
                incoming = (row.get("Inn") or row.get("In") or row.get("Credit") or "").strip()
                outgoing = (row.get("Ut") or row.get("Out") or row.get("Debit") or "").strip()
                signed_amount = (row.get("Belop") or row.get("Beløp") or row.get("Amount") or "").strip()
                amount = 0.0
                if signed_amount:
                    amount = normalize_amount(signed_amount)
                elif incoming:
                    amount = abs(normalize_amount(incoming))
                elif outgoing:
                    amount = -abs(normalize_amount(outgoing))
                if not date or not description or amount == 0:
                    continue
                rows.append({"date": date, "description": description, "amount": amount})
        return rows

    def _extract_invoice_number(self, description: str) -> str:
        match = re.search(r"(?:faktura|invoice)\s+(\d+)", description, re.IGNORECASE)
        return match.group(1) if match else ""

    def _extract_customer_name(self, description: str) -> str:
        match = re.search(
            r"(?:innbetaling fra|payment from|betaling fra|zahlung von|paiement de|pago de)\s+(.+?)(?:\s*/\s*(?:faktura|invoice)|$)",
            description,
            re.IGNORECASE,
        )
        return _clean_party_name(match.group(1)) if match else ""

    def _extract_supplier_name(self, description: str) -> str:
        match = re.search(r"(?:betaling|payment)\s+(?:fornecedor|lieferant|supplier|proveedor|fournisseur|leverandor)\s+(.+)", description, re.IGNORECASE)
        if match:
            return _clean_party_name(match.group(1))
        match = re.search(r"(?:fornecedor|lieferant|supplier|proveedor|fournisseur|leverandor)\s+(.+)", description, re.IGNORECASE)
        return _clean_party_name(match.group(1)) if match else ""

    def _list_customer_invoices(self, customer_id: int) -> list[dict]:
        cache = getattr(self, "_customer_invoice_cache", {})
        if customer_id in cache:
            return cache[customer_id]
        today = datetime.date.today()
        invoices = self.list_all(
            "invoice",
            params={
                "customerId": customer_id,
                "invoiceDateFrom": (today - datetime.timedelta(days=3650)).isoformat(),
                "invoiceDateTo": (today + datetime.timedelta(days=1)).isoformat(),
                "fields": "id,invoiceNumber,amountOutstanding,amountOutstandingTotal,amountCurrencyOutstanding,amountCurrencyOutstandingTotal,amount,invoiceDueDate",
                "sorting": "invoiceDueDate",
            },
        )
        cache[customer_id] = invoices
        self._customer_invoice_cache = cache
        return invoices

    def _pick_customer_invoice(self, row: dict) -> dict | None:
        invoice_number = self._extract_invoice_number(row["description"])
        if invoice_number:
            cache = getattr(self, "_invoice_cache", {})
            if invoice_number in cache:
                cached_invoice = cache[invoice_number]
                if cached_invoice:
                    return cached_invoice
            today = datetime.date.today()
            invoice = self.client.find_first(
                "invoice",
                params={
                    "invoiceNumber": invoice_number,
                    "invoiceDateFrom": (today - datetime.timedelta(days=3650)).isoformat(),
                    "invoiceDateTo": (today + datetime.timedelta(days=1)).isoformat(),
                    "fields": "id,invoiceNumber,amountOutstanding,amountOutstandingTotal,amountCurrencyOutstanding,amountCurrencyOutstandingTotal,amount,invoiceDueDate",
                },
            )
            cache[invoice_number] = invoice
            self._invoice_cache = cache
            if invoice:
                return invoice

        customer_name = self._extract_customer_name(row["description"])
        if not customer_name:
            return None

        customer = self.find_customer(name=customer_name, fields="id,name,organizationNumber")
        if not customer or not customer.get("id"):
            return None

        target_amount = abs(row["amount"])
        ranked: list[tuple[float, str, dict]] = []
        for invoice in self._list_customer_invoices(int(customer["id"])):
            outstanding = float(
                invoice.get("amountOutstandingTotal")
                or invoice.get("amountOutstanding")
                or invoice.get("amountCurrencyOutstandingTotal")
                or invoice.get("amountCurrencyOutstanding")
                or invoice.get("amount")
                or 0.0
            )
            if outstanding <= 0:
                continue
            ranked.append((abs(outstanding - target_amount), str(invoice.get("invoiceDueDate") or ""), invoice))

        if not ranked:
            return None

        ranked.sort(key=lambda item: (item[0], item[1]))
        return ranked[0][2]

    def _pay_customer_invoice(self, invoice: dict, row: dict) -> bool:
        invoice_id = invoice.get("id")
        if not invoice_id:
            return False

        try:
            self.client.put(
                f"invoice/{invoice_id}/:payment",
                params={
                    "paymentDate": row["date"],
                    "paymentTypeId": self.resolve_invoice_payment_type_id(),
                    "paidAmount": abs(row["amount"]),
                },
            )
            return True
        except Exception:
            logger.warning("bank_reconciliation_customer_payment_failed", invoice_id=invoice_id, date=row["date"])
            return False

    def _find_supplier_open_invoices(self, supplier_name: str, payment_date: str) -> list[dict]:
        cache = getattr(self, "_supplier_invoice_cache", {})
        if supplier_name in cache:
            return cache[supplier_name]

        supplier = self.find_supplier(name=supplier_name, fields="id,name,organizationNumber")
        if not supplier or not supplier.get("id"):
            cache[supplier_name] = []
            self._supplier_invoice_cache = cache
            return []

        invoices: list[dict] = []
        try:
            invoices = self.list_all(
                "supplierInvoice",
                params={
                    "supplierId": supplier["id"],
                    "invoiceDateFrom": (datetime.date.fromisoformat(payment_date) - datetime.timedelta(days=3650)).isoformat(),
                    "invoiceDateTo": (datetime.date.fromisoformat(payment_date) + datetime.timedelta(days=1)).isoformat(),
                    "fields": "id,invoiceNumber,amount,outstandingAmount,invoiceDueDate,supplier(id,name),voucher(id)",
                    "sorting": "invoiceDueDate",
                },
            )
        except TripletexAPIError as exc:
            if exc.status_code != 403:
                raise

        if not invoices:
            try:
                invoices = self.list_all(
                    "incomingInvoice/search",
                    params={
                        "vendorId": supplier["id"],
                        "invoiceDateFrom": (datetime.date.fromisoformat(payment_date) - datetime.timedelta(days=3650)).isoformat(),
                        "invoiceDateTo": (datetime.date.fromisoformat(payment_date) + datetime.timedelta(days=1)).isoformat(),
                        "status": "ledger",
                        "fields": "voucherId,invoiceHeader(vendorId,invoiceNumber,invoiceAmount,dueDate,description)",
                        "sorting": "invoiceHeader.dueDate",
                    },
                )
            except TripletexAPIError as exc:
                if exc.status_code == 403:
                    invoices = []
                else:
                    raise

        cache[supplier_name] = invoices
        self._supplier_invoice_cache = cache
        return invoices

    def _pick_supplier_invoice(self, supplier_name: str, row: dict) -> dict | None:
        invoices = self._find_supplier_open_invoices(supplier_name, row["date"])
        if not invoices:
            return None

        allocations = getattr(self, "_supplier_payment_allocations", {})
        target_amount = abs(row["amount"])
        ranked: list[tuple[float, str, dict]] = []

        for invoice in invoices:
            header = invoice.get("invoiceHeader", {}) if isinstance(invoice.get("invoiceHeader"), dict) else {}
            invoice_id = invoice.get("id")
            voucher_id = invoice.get("voucherId") or (invoice.get("voucher", {}) or {}).get("id")
            allocation_key = f"invoice:{invoice_id}" if invoice_id else f"voucher:{voucher_id}"
            invoice_amount = float(invoice.get("outstandingAmount") or invoice.get("amount") or header.get("invoiceAmount") or 0)
            remaining = invoice_amount - allocations.get(allocation_key, 0.0)
            if remaining <= 0:
                continue
            ranked.append((abs(remaining - target_amount), str(invoice.get("invoiceDueDate") or header.get("dueDate") or ""), invoice))

        if not ranked:
            return None

        ranked.sort(key=lambda item: (item[0], item[1]))
        return ranked[0][2]

    def _pay_supplier_invoice(self, invoice: dict, row: dict) -> bool:
        invoice_id = invoice.get("id")
        voucher_id = invoice.get("voucherId") or (invoice.get("voucher", {}) or {}).get("id")
        allocation_key = f"invoice:{invoice_id}" if invoice_id else f"voucher:{voucher_id}"

        try:
            if invoice_id:
                self.client.post(
                    f"supplierInvoice/{invoice_id}/:addPayment",
                    params={
                        "paymentType": 0,
                        "amount": abs(row["amount"]),
                        "paymentDate": row["date"],
                        "useDefaultPaymentType": True,
                        "partialPayment": True,
                    },
                )
            elif voucher_id:
                self.client.post(
                    f"incomingInvoice/{voucher_id}/addPayment",
                    json={
                        "amountCurrency": abs(row["amount"]),
                        "paymentDate": row["date"],
                        "useDefaultPaymentType": True,
                        "partialPayment": True,
                    },
                )
            else:
                return False
        except Exception:
            logger.warning("bank_reconciliation_supplier_payment_failed", invoice_id=invoice_id, voucher_id=voucher_id, date=row["date"])
            return False

        allocations = getattr(self, "_supplier_payment_allocations", {})
        allocations[allocation_key] = allocations.get(allocation_key, 0.0) + abs(row["amount"])
        self._supplier_payment_allocations = allocations
        return True

    def execute(self) -> dict:
        rows = self._read_statement_rows()
        customer_matches = 0
        supplier_matches = 0

        for row in rows:
            normalized_description = row["description"].lower()
            if any(token in normalized_description for token in SKIP_DESCRIPTION_TOKENS):
                continue

            if row["amount"] > 0:
                invoice = self._pick_customer_invoice(row)
                if invoice and self._pay_customer_invoice(invoice, row):
                    customer_matches += 1
                continue

            supplier_name = self._extract_supplier_name(row["description"])
            if not supplier_name:
                continue

            invoice = self._pick_supplier_invoice(supplier_name, row)
            if invoice and self._pay_supplier_invoice(invoice, row):
                supplier_matches += 1

        return {
            "status": "success",
            "customer_matches": customer_matches,
            "supplier_matches": supplier_matches,
            "rows_processed": len(rows),
        }
