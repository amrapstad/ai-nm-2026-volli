import datetime

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)


class PaymentHandler(BaseHandler):
    def _list_customer_invoices(self, customer_id: int) -> list[dict]:
        today = datetime.date.today()
        response = self.client.get(
            "invoice",
            params={
                "customerId": customer_id,
                "invoiceDateFrom": (today - datetime.timedelta(days=3650)).isoformat(),
                "invoiceDateTo": (today + datetime.timedelta(days=1)).isoformat(),
                "fields": "id,invoiceNumber,amount,amountExcludingVatCurrency,amountOutstanding,amountOutstandingTotal,amountCurrencyOutstanding,amountCurrencyOutstandingTotal,orderLines(description)",
            },
        )
        return response.get("values", []) if response else []

    def execute(self) -> dict:
        try:
            logger.info("executing_payment_handler", task=self.task.task_type)

            organization_number = self.entities.get("organizationNumber", "")
            if not organization_number:
                return {"status": "failed", "reason": "No organization number extracted."}

            customer = self.find_customer(
                organization_number=organization_number,
                fields="id,name,organizationNumber",
            )
            if not customer:
                return {"status": "failed", "reason": f"Customer with org {organization_number} not found."}

            invoices = self._list_customer_invoices(customer["id"])
            if not invoices:
                return {"status": "failed", "reason": "No invoices found for customer."}

            target_amount = self.entities.get("amount")
            target_currency_amount = self.entities.get("paidAmountCurrency") or self.entities.get("invoiceCurrencyAmount")
            target_description = str(self.entities.get("description", "")).lower()
            target_invoice = None

            for invoice in invoices:
                outstanding = invoice.get("amountOutstandingTotal")
                if outstanding is None:
                    outstanding = invoice.get("amountOutstanding")
                if outstanding is None or outstanding <= 0:
                    continue

                if target_currency_amount is not None:
                    currency_outstanding = invoice.get("amountCurrencyOutstandingTotal")
                    if currency_outstanding is None:
                        currency_outstanding = invoice.get("amountCurrencyOutstanding")
                    if currency_outstanding not in (None, target_currency_amount):
                        continue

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
                for invoice in invoices:
                    outstanding = invoice.get("amountOutstandingTotal")
                    if outstanding is None:
                        outstanding = invoice.get("amountOutstanding")
                    if outstanding and outstanding > 0:
                        target_invoice = invoice
                        break

            if not target_invoice:
                return {"status": "failed", "reason": "No outstanding invoices found."}

            invoice_id = target_invoice["id"]
            amount_to_pay = self.entities.get("paymentAmount")
            if amount_to_pay is None:
                amount_to_pay = target_invoice.get("amountOutstandingTotal")
            if amount_to_pay is None:
                amount_to_pay = target_invoice.get("amountOutstanding", target_invoice.get("amount", 0))

            params = {
                "paymentDate": datetime.date.today().isoformat(),
                "paymentTypeId": self.resolve_invoice_payment_type_id(),
                "paidAmount": amount_to_pay,
            }
            paid_amount_currency = self.entities.get("paidAmountCurrency") or self.entities.get("invoiceCurrencyAmount")
            if paid_amount_currency is not None:
                params["paidAmountCurrency"] = paid_amount_currency

            self.client.put(
                f"invoice/{invoice_id}/:payment",
                params=params,
            )

            return {"status": "success", "invoice_paid": invoice_id}
        except Exception as exc:
            logger.error("payment_handler_exception", error=str(exc), exc_info=True)
            return {"status": "failed", "reason": str(exc)}
