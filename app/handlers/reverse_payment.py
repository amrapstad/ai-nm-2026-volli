import datetime

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)


class ReversePaymentHandler(BaseHandler):
    def _list_customer_invoices(self, customer_id: int) -> list[dict]:
        today = datetime.date.today()
        response = self.client.get(
            "invoice",
            params={
                "customerId": customer_id,
                "invoiceDateFrom": (today - datetime.timedelta(days=3650)).isoformat(),
                "invoiceDateTo": (today + datetime.timedelta(days=1)).isoformat(),
                "fields": "id,invoiceNumber,amountExcludingVatCurrency,amountOutstanding,amountOutstandingTotal,orderLines(description)",
            },
        )
        return response.get("values", []) if response else []

    def _select_invoice(self, invoices: list[dict]) -> dict | None:
        target_amount = self.entities.get("amount")
        target_description = str(self.entities.get("description", "")).lower()

        for invoice in invoices:
            if target_amount is not None and invoice.get("amountExcludingVatCurrency") not in (None, target_amount):
                continue

            if target_description:
                descriptions = " ".join(
                    str(line.get("description", "")) for line in invoice.get("orderLines", []) if isinstance(line, dict)
                ).lower()
                if target_description not in descriptions:
                    continue

            return invoice

        return invoices[0] if invoices else None

    def _find_payment_voucher_id(self, invoice_id: int) -> int | None:
        response = self.client.get(
            f"invoice/{invoice_id}",
            params={"fields": "id,voucher(id),postings(amount,date,voucher(id))"},
        )
        invoice = response.get("value", {}) if response else {}
        invoice_voucher_id = ((invoice.get("voucher") or {}).get("id"))
        postings = invoice.get("postings") or []

        payment_postings = [
            posting
            for posting in postings
            if isinstance(posting, dict)
            and posting.get("amount") is not None
            and float(posting["amount"]) < 0
            and ((posting.get("voucher") or {}).get("id")) not in (None, invoice_voucher_id)
        ]
        if not payment_postings:
            return None

        payment_postings.sort(key=lambda posting: str(posting.get("date", "")), reverse=True)
        return (payment_postings[0].get("voucher") or {}).get("id")

    def execute(self) -> dict:
        try:
            logger.info("executing_reverse_payment_handler", task=self.task.task_type)

            customer = self.find_customer(
                organization_number=self.entities.get("organizationNumber"),
                name=self.entities.get("customerName"),
                fields="id,name,organizationNumber",
            )
            if not customer:
                return {"status": "failed", "reason": "Customer not found."}

            invoices = self._list_customer_invoices(customer["id"])
            if not invoices:
                return {"status": "failed", "reason": "No invoices found for customer."}

            target_invoice = self._select_invoice(invoices)
            if not target_invoice:
                return {"status": "failed", "reason": "No invoice matched payment reversal request."}

            payment_voucher_id = self._find_payment_voucher_id(target_invoice["id"])
            if not payment_voucher_id:
                return {"status": "failed", "reason": "Could not identify payment voucher to reverse."}

            response = self.client.put(
                f"ledger/voucher/{payment_voucher_id}/:reverse",
                params={"date": datetime.date.today().isoformat()},
            )
            reversed_voucher_id = (response.get("value") or {}).get("id") if response else None
            return {
                "status": "success",
                "invoice_id": target_invoice["id"],
                "reversed_voucher_id": reversed_voucher_id or payment_voucher_id,
            }
        except Exception as exc:
            logger.error("reverse_payment_handler_exception", error=str(exc), exc_info=True)
            return {"status": "failed", "reason": str(exc)}
