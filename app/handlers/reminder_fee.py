import datetime

from app.handlers.base import BaseHandler
from app.planning.api_rules import SALES_VAT_TYPE_BY_RATE


class ReminderFeeHandler(BaseHandler):
    def _list_candidate_invoices(self) -> list[dict]:
        today = datetime.date.today()
        response = self.client.get(
            "invoice",
            params={
                "invoiceDateFrom": (today - datetime.timedelta(days=3650)).isoformat(),
                "invoiceDateTo": (today + datetime.timedelta(days=1)).isoformat(),
                "fields": "id,invoiceNumber,invoiceDueDate,amountOutstanding,amountOutstandingTotal,customer(id,name,organizationNumber,email)",
                "sorting": "invoiceDueDate",
            },
        )
        return response.get("values", []) if response else []

    def _pick_overdue_invoice(self) -> dict | None:
        today = datetime.date.today().isoformat()
        candidates = []
        for invoice in self._list_candidate_invoices():
            outstanding = invoice.get("amountOutstandingTotal")
            if outstanding is None:
                outstanding = invoice.get("amountOutstanding")
            if not outstanding or outstanding <= 0:
                continue
            due_date = str(invoice.get("invoiceDueDate") or "")
            if due_date and due_date < today:
                candidates.append(invoice)
        candidates.sort(key=lambda invoice: str(invoice.get("invoiceDueDate") or ""))
        return candidates[0] if candidates else None

    def _create_reminder_fee_invoice(self, invoice: dict) -> int | None:
        customer = invoice.get("customer") or {}
        customer_id = customer.get("id")
        if not customer_id:
            return None

        today = datetime.date.today()
        charge_amount = float(self.entities.get("reminderChargeAmount") or 0.0)
        income_account = self.find_account(number=3400, fields="id,number,name")
        description = f"Reminder fee for invoice {invoice.get('invoiceNumber') or invoice.get('id')}"

        product_payload = {
            "name": description,
            "description": description,
            "priceExcludingVatCurrency": charge_amount,
            "vatType": {"id": SALES_VAT_TYPE_BY_RATE[0]},
        }
        if income_account and income_account.get("id"):
            product_payload["account"] = {"id": income_account["id"]}

        product_response = self.client.post("product", json=product_payload)
        product_id = product_response.get("value", {}).get("id")

        order_response = self.client.post(
            "order",
            json={
                "customer": {"id": customer_id},
                "orderDate": today.isoformat(),
                "deliveryDate": today.isoformat(),
            },
        )
        order_id = order_response.get("value", {}).get("id")
        if not order_id:
            return None

        line_payload = {
            "order": {"id": order_id},
            "description": description,
            "count": 1.0,
            "unitPriceExcludingVatCurrency": charge_amount,
            "vatType": {"id": SALES_VAT_TYPE_BY_RATE[0]},
        }
        if product_id:
            line_payload["product"] = {"id": product_id}

        self.client.post("order/orderline", json=line_payload)

        invoice_response = self.post_invoice_with_bank_account_retry(
            {
                "invoiceDate": today.isoformat(),
                "invoiceDueDate": (today + datetime.timedelta(days=14)).isoformat(),
                "orders": [{"id": order_id}],
            }
        )
        fee_invoice_id = invoice_response.get("value", {}).get("id")
        if not fee_invoice_id:
            return None

        send_params = {"sendType": "EMAIL"}
        customer_email = customer.get("email")
        if customer_email:
            send_params["overrideEmailAddress"] = customer_email
        try:
            self.client.put(f"invoice/{fee_invoice_id}/:send", params=send_params)
        except Exception:
            self.client.put(f"invoice/{fee_invoice_id}/:send", params={"sendType": "MANUAL"})

        return int(fee_invoice_id)

    def execute(self) -> dict:
        invoice = self._pick_overdue_invoice()
        if not invoice or not invoice.get("id"):
            return {"status": "failed", "reason": "No overdue invoice found"}

        fee_invoice_id = self._create_reminder_fee_invoice(invoice)
        self.client.put(
            f"invoice/{invoice['id']}/:payment",
            params={
                "paymentDate": datetime.date.today().isoformat(),
                "paymentTypeId": self.resolve_invoice_payment_type_id(),
                "paidAmount": float(self.entities.get("partialPaymentAmount") or 0.0),
            },
        )
        return {"status": "success", "invoice_id": invoice["id"], "fee_invoice_id": fee_invoice_id}
