import datetime

from app.clients.tripletex import TripletexAPIError
from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)


class SupplierInvoiceHandler(BaseHandler):
    def _resolve_account_payload(self, account_number: int) -> dict:
        account = self.find_account(number=account_number, fields="id,number,name")
        if account and account.get("id") is not None:
            payload = {"id": account["id"], "number": int(account_number)}
            if account.get("name"):
                payload["name"] = account["name"]
            return payload
        return {"number": int(account_number)}

    def _resolve_or_create_supplier(self) -> dict | None:
        supplier = self.find_supplier(
            organization_number=self.entities.get("organizationNumber"),
            email=self.entities.get("supplierEmail"),
            fields="id,name,organizationNumber,email",
        )
        if supplier:
            return supplier

        supplier_payload: dict[str, object] = {}
        if self.entities.get("supplierName"):
            supplier_payload["name"] = self.entities["supplierName"]
        if self.entities.get("organizationNumber"):
            supplier_payload["organizationNumber"] = self.entities["organizationNumber"]
        if self.entities.get("supplierEmail"):
            supplier_payload["email"] = self.entities["supplierEmail"]
        if not supplier_payload:
            return None

        response = self.client.post("supplier", json=supplier_payload)
        return response.get("value", {})

    def _post_voucher_fallback(
        self,
        invoice_date: str,
        description: str,
        amount_incl_vat: float,
        account_number: int,
        supplier_id: int | None,
        vat_rate: float | None,
        invoice_number: str | None,
    ) -> dict:
        vat_amount = 0.0
        net_amount = float(amount_incl_vat)
        if vat_rate and float(vat_rate) > 0:
            vat_fraction = float(vat_rate) / (100.0 + float(vat_rate))
            vat_amount = round(float(amount_incl_vat) * vat_fraction, 2)
            net_amount = round(float(amount_incl_vat) - vat_amount, 2)

        expense_posting = {
            "date": invoice_date,
            "description": description,
            "account": self._resolve_account_payload(account_number),
            "amount": net_amount,
        }

        liability_posting = {
            "date": invoice_date,
            "description": description,
            "account": self._resolve_account_payload(2400),
            "amount": -float(amount_incl_vat),
        }
        if supplier_id is not None:
            liability_posting["supplier"] = {"id": int(supplier_id)}

        postings = [expense_posting]
        if vat_amount > 0:
            postings.append(
                {
                    "date": invoice_date,
                    "description": description,
                    "account": self._resolve_account_payload(2710),
                    "amount": vat_amount,
                }
            )
        postings.append(liability_posting)
        voucher_payload: dict[str, object] = {
            "date": invoice_date,
            "description": description,
            "postings": postings,
        }
        if invoice_number:
            voucher_payload["vendorInvoiceNumber"] = invoice_number

        response = self.client.post("ledger/voucher", json=voucher_payload)
        result = response.get("value", {}) if response else {}
        return {
            "status": "success",
            "voucher_id": result.get("id"),
            "voucher_number": result.get("voucherNumber"),
            "invoice_life_cycle": "voucher_fallback",
        }

    def execute(self) -> dict:
        logger.info("executing_supplier_invoice_handler", task_type=self.task.task_type)

        supplier = self._resolve_or_create_supplier()
        if not supplier or not supplier.get("id"):
            return {"status": "failed", "reason": "Supplier could not be resolved."}

        invoice_number = self.entities.get("invoiceNumber")
        existing_invoice = self.find_incoming_invoice(
            invoice_number=invoice_number,
            vendor_id=supplier["id"],
        )
        if existing_invoice:
            return {
                "status": "success",
                "voucher_id": existing_invoice.get("voucherId"),
                "invoice_status": "already_exists",
            }

        account_number = self.entities.get("accountNumber")
        account = self.find_account(
            number=account_number,
            fields="id,number,name",
            is_applicable_for_supplier_invoice=True,
        )
        if not account:
            return {"status": "failed", "reason": f"Account {account_number} could not be resolved."}

        vat_rate = self.entities.get("vatRate")
        vat_type = self.find_vat_type(
            percentage=vat_rate,
            type_of_vat="INCOMING_INVOICE",
            fields="id,name,percentage",
        )
        if not vat_type:
            vat_type = self.find_vat_type(
                percentage=vat_rate,
                type_of_vat="INCOMING",
                fields="id,name,percentage",
            )
        if not vat_type and vat_rate is not None:
            logger.warning("supplier_invoice_vat_type_missing", vat_rate=vat_rate)

        amount_incl_vat = self.entities.get("amountInclVat")
        if amount_incl_vat is None:
            return {"status": "failed", "reason": "No supplier invoice amount extracted."}

        invoice_date = self.entities.get("invoiceDate") or datetime.date.today().isoformat()
        due_date = self.entities.get("dueDate")
        if not due_date:
            due_date = (datetime.date.fromisoformat(invoice_date) + datetime.timedelta(days=14)).isoformat()

        description = self.entities.get("description") or self.entities.get("supplierName") or "Supplier invoice"
        payload = {
            "invoiceHeader": {
                "vendorId": supplier["id"],
                "invoiceDate": invoice_date,
                "dueDate": due_date,
                "invoiceAmount": float(amount_incl_vat),
                "description": description,
                "invoiceNumber": invoice_number,
            },
            "orderLines": [
                {
                    "row": 1,
                    "externalId": invoice_number or f"supplier-invoice-{supplier['id']}",
                    "description": description,
                    "accountId": account["id"],
                    "count": 1,
                    "amountInclVat": float(amount_incl_vat),
                    "vendorId": supplier["id"],
                }
            ],
        }
        if vat_type and vat_type.get("id") is not None:
            payload["orderLines"][0]["vatTypeId"] = vat_type["id"]

        try:
            response = self.client.post(
                "incomingInvoice",
                json=payload,
                params={"sendTo": "ledger"},
            )
        except TripletexAPIError as exc:
            if exc.status_code != 403:
                raise
            logger.warning("supplier_invoice_incoming_invoice_forbidden_falling_back_to_voucher", supplier_id=supplier["id"])
            return self._post_voucher_fallback(
                invoice_date,
                description,
                float(amount_incl_vat),
                int(account_number),
                int(supplier["id"]),
                float(vat_rate) if vat_rate is not None else None,
                invoice_number,
            )

        result = response.get("value", {}) if response else {}
        return {
            "status": "success",
            "voucher_id": result.get("voucherId"),
            "voucher_number": result.get("voucherNumber"),
            "invoice_life_cycle": result.get("invoiceLifeCycle"),
        }
