from app.handlers.base import BaseHandler
from app.logging_utils import get_logger
from app.planning.api_rules import SALES_VAT_TYPE_BY_RATE
import datetime

logger = get_logger(__name__)


class InvoiceHandler(BaseHandler):
    def _create_invoice_with_retry(self, invoice_payload: dict, params: dict | None = None) -> dict:
        return self.post_invoice_with_bank_account_retry(invoice_payload, params=params)

    def _resolve_customer_id(self) -> int | None:
        customer_id = self.entities.get("customerId")
        if customer_id:
            return customer_id

        customer = self.find_customer(
            organization_number=self.entities.get("organizationNumber"),
            name=self.entities.get("customerName"),
            fields="id,name,organizationNumber",
        )
        if customer:
            return customer["id"]
        return None

    def _resolve_line_items(self) -> list[dict]:
        line_items = self.entities.get("lineItems")
        if isinstance(line_items, list) and line_items:
            return line_items

        amount = self.entities.get("amount")
        if amount is None:
            return []

        return [
            {
                "description": self.entities.get("description", "Invoice line"),
                "count": 1,
                "unitPriceExcludingVatCurrency": amount,
                "vatRate": self.entities.get("vatRate", 25),
            }
        ]

    def _register_full_payment(self, invoice_id: int, created_invoice: dict | None = None) -> None:
        created_invoice = created_invoice or {}
        amount_to_pay = created_invoice.get("amountOutstandingTotal")
        if amount_to_pay is None:
            amount_to_pay = created_invoice.get("amountOutstanding")
        if amount_to_pay is None:
            amount_to_pay = created_invoice.get("amount")

        if amount_to_pay is None:
            invoice_details = self.client.get(
                f"invoice/{invoice_id}",
                params={"fields": "id,amount,amountOutstanding,amountOutstandingTotal"},
            )
            invoice_value = invoice_details.get("value", {}) if invoice_details else {}
            amount_to_pay = invoice_value.get("amountOutstandingTotal")
            if amount_to_pay is None:
                amount_to_pay = invoice_value.get("amountOutstanding", invoice_value.get("amount"))

        if amount_to_pay is None:
            raise ValueError("Could not determine invoice amount to pay")

        self.client.put(
            f"invoice/{invoice_id}/:payment",
            params={
                "paymentDate": datetime.date.today().isoformat(),
                "paymentTypeId": self.resolve_invoice_payment_type_id(),
                "paidAmount": amount_to_pay,
            },
        )

    def _estimate_invoice_total_currency(self, line_items: list[dict]) -> float:
        total = 0.0
        for line_item in line_items:
            count = float(line_item.get("count", 1))
            unit_price = float(line_item["unitPriceExcludingVatCurrency"])
            vat_rate = float(line_item.get("vatRate", self.entities.get("vatRate", 25)))
            total += count * unit_price * (1 + vat_rate / 100.0)
        return round(total, 2)

    def execute(self) -> dict:
        logger.info("executing_invoice_handler", task_type=self.task.task_type)

        customer_id = self._resolve_customer_id()
        if not customer_id:
            logger.error("missing_customer_for_invoice")
            return {"status": "failed", "reason": "No customer to attach to invoice"}

        invoice_date = self.entities.get("date") or datetime.date.today().isoformat()
        invoice_due_date = self.entities.get("dueDate")
        if not invoice_due_date:
            invoice_due_date = (datetime.date.fromisoformat(invoice_date) + datetime.timedelta(days=14)).isoformat()

        order_payload = {
            "customer": {"id": customer_id},
            "orderDate": invoice_date,
            "deliveryDate": invoice_date,
        }

        if self.entities.get("receiverEmail"):
            order_payload["receiverEmail"] = self.entities["receiverEmail"]

        if self.task.task_type == "create_invoice":
            order_resp = self.client.post("order", json=order_payload)
            order_id = order_resp.get("value", {}).get("id")
            if not order_id:
                return {"status": "failed", "reason": "Order creation failed"}

            line_items = self._resolve_line_items()
            if not line_items:
                return {"status": "failed", "reason": "No invoice lines extracted"}

            for line_item in line_items:
                vat_rate = int(line_item.get("vatRate", 25))
                product_number = line_item.get("productNumber")
                description = line_item.get("description") or f"Product {product_number or order_id}"
                line_payload = {
                    "order": {"id": order_id},
                    "description": description,
                    "count": float(line_item.get("count", 1)),
                    "unitPriceExcludingVatCurrency": float(line_item["unitPriceExcludingVatCurrency"]),
                    "vatType": {"id": SALES_VAT_TYPE_BY_RATE.get(vat_rate, 3)},
                }

                if product_number:
                    product = self.find_product(
                        product_number=product_number,
                        number=product_number,
                        fields="id,number,name",
                    )
                    if product:
                        line_payload["product"] = {"id": product["id"]}

                self.client.post("order/orderline", json=line_payload)

            invoice_payload = {
                "invoiceDate": invoice_date,
                "invoiceDueDate": invoice_due_date,
                "orders": [{"id": order_id}]
            }
            invoice_params = None
            if self.entities.get("registerPaymentAfterCreate"):
                invoice_params = {
                    "paymentTypeId": self.resolve_invoice_payment_type_id(),
                    "paidAmount": self._estimate_invoice_total_currency(line_items),
                }

            inv_resp = self._create_invoice_with_retry(invoice_payload, params=invoice_params)
            created_invoice = inv_resp.get("value", {})
            invoice_id = created_invoice.get("id")
            if not invoice_id:
                return {"status": "failed", "reason": "Invoice creation failed"}

            if self.entities.get("sendToCustomer"):
                send_type = "EMAIL"
                try:
                    self.client.put(
                        f"invoice/{invoice_id}/:send",
                        params={"sendType": send_type, "overrideEmailAddress": self.entities.get("receiverEmail")},
                    )
                except Exception:
                    logger.warning("invoice_send_failed_falling_back_to_manual", invoice_id=invoice_id)
                    self.client.put(f"invoice/{invoice_id}/:send", params={"sendType": "MANUAL"})

            if self.entities.get("registerPaymentAfterCreate") and not invoice_params:
                self._register_full_payment(invoice_id, created_invoice)

            return {"status": "success", "invoice_id": invoice_id}

        return {"status": "unhandled_task"}
