import datetime

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)


class CreditNoteHandler(BaseHandler):
    def _list_customer_invoices(self, customer_id: int) -> list[dict]:
        today = datetime.date.today()
        response = self.client.get(
            "invoice",
            params={
                "customerId": customer_id,
                "invoiceDateFrom": (today - datetime.timedelta(days=3650)).isoformat(),
                "invoiceDateTo": (today + datetime.timedelta(days=1)).isoformat(),
                "fields": "id,invoiceNumber,amountExcludingVatCurrency,orderLines(description)",
            },
        )
        return response.get("values", []) if response else []

    def execute(self) -> dict:
        try:
            organization_number = self.entities.get("organizationNumber")
            if not organization_number:
                return {"status": "failed", "reason": "Missing organization number"}

            customer = self.find_customer(
                organization_number=organization_number,
                fields="id,name,organizationNumber",
            )
            if not customer:
                return {"status": "failed", "reason": f"Customer {organization_number} not found"}

            target_amount = self.entities.get("amount")
            target_description = str(self.entities.get("description", "")).lower()
            target_invoice = None

            for invoice in self._list_customer_invoices(customer["id"]):
                if target_amount is not None and invoice.get("amountExcludingVatCurrency") not in (None, target_amount):
                    continue

                if target_description:
                    descriptions = " ".join(
                        str(line.get("description", "")) for line in invoice.get("orderLines", []) if isinstance(line, dict)
                    ).lower()
                    if target_description not in descriptions:
                        continue

                target_invoice = invoice
                break

            if not target_invoice:
                return {"status": "failed", "reason": "Could not locate invoice to credit"}

            response = self.client.put(
                f"invoice/{target_invoice['id']}/:createCreditNote",
                params={
                    "date": datetime.date.today().isoformat(),
                    "comment": self.entities.get("comment") or self.entities.get("description"),
                    "sendToCustomer": False,
                },
            )

            credit_note_id = response.get("value", {}).get("id")
            return {"status": "success", "credit_note_id": credit_note_id}
        except Exception as exc:
            logger.error("credit_note_handler_exception", error=str(exc), exc_info=True)
            return {"status": "failed", "reason": str(exc)}
