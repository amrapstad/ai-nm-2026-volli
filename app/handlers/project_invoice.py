import datetime

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger
from app.planning.api_rules import SALES_VAT_TYPE_BY_RATE

logger = get_logger(__name__)


class ProjectInvoiceHandler(BaseHandler):
    def _post_invoice(self, payload: dict) -> dict:
        return self.post_invoice_with_bank_account_retry(payload)

    def _resolve_customer(self) -> dict | None:
        return self.find_customer(
            organization_number=self.entities.get("organizationNumber"),
            name=self.entities.get("customerName"),
            fields="id,name,organizationNumber",
        )

    def _resolve_project(self) -> dict | None:
        return self.find_project(
            name=self.entities.get("projectName"),
            fields="id,name",
        )

    def _resolve_employee(self) -> dict | None:
        email = self.entities.get("managerEmail") or self.entities.get("employeeEmail")
        return self.find_employee(email=email, fields="id,email")

    def _create_invoice_for_order(self, order_id: int, invoice_date: str) -> dict:
        due_date = (datetime.date.fromisoformat(invoice_date) + datetime.timedelta(days=14)).isoformat()
        response = self._post_invoice(
            {
                "invoiceDate": invoice_date,
                "invoiceDueDate": due_date,
                "orders": [{"id": order_id}],
            }
        )
        return response.get("value", {})

    def _execute_fixed_price_flow(self, customer: dict, project: dict, employee: dict | None) -> dict:
        fixed_price = float(self.entities["fixedPrice"])
        invoice_percentage = float(self.entities.get("invoicePercentage", 100))
        invoice_date = self.entities.get("date") or datetime.date.today().isoformat()

        order_response = self.client.post(
            "order",
            json={
                "customer": {"id": customer["id"]},
                "project": {"id": project["id"]},
                "orderDate": invoice_date,
                "deliveryDate": invoice_date,
            },
        )
        order_id = order_response.get("value", {}).get("id")
        if not order_id:
            return {"status": "failed", "reason": "Order creation failed"}

        self.client.post(
            "order/orderline",
            json={
                "order": {"id": order_id},
                "description": f"Partial payment {invoice_percentage:g}% for {self.entities['projectName']}",
                "count": 1,
                "unitPriceExcludingVatCurrency": round(fixed_price * invoice_percentage / 100.0, 2),
                "vatType": {"id": SALES_VAT_TYPE_BY_RATE[25]},
            },
        )

        invoice_value = self._create_invoice_for_order(order_id, invoice_date)
        return {"status": "success", "invoice_id": invoice_value.get("id")}

    def _execute_hours_flow(self, customer: dict, project: dict, employee: dict | None) -> dict:
        if not employee:
            return {"status": "failed", "reason": "Employee not found for project hours flow"}

        activity_name = self.entities.get("activityName")
        if not activity_name:
            return {"status": "failed", "reason": "Missing activity for project hours flow"}

        activity = self.client.find_first("activity", params={"name": activity_name, "fields": "id,name"})
        if not activity:
            return {"status": "failed", "reason": f"Activity '{activity_name}' not found"}

        hours = float(self.entities["hours"])
        hourly_rate = float(self.entities["hourlyRate"])
        entry_date = self.entities.get("date") or datetime.date.today().isoformat()

        self.client.post(
            "timesheet/entry",
            json={
                "employee": {"id": employee["id"]},
                "project": {"id": project["id"]},
                "activity": {"id": activity["id"]},
                "date": entry_date,
                "hours": hours,
            },
        )

        order_response = self.client.post(
            "order",
            json={
                "customer": {"id": customer["id"]},
                "project": {"id": project["id"]},
                "orderDate": entry_date,
                "deliveryDate": entry_date,
            },
        )
        order_id = order_response.get("value", {}).get("id")
        if not order_id:
            return {"status": "failed", "reason": "Order creation failed"}

        self.client.post(
            "order/orderline",
            json={
                "order": {"id": order_id},
                "description": f"{activity_name} - {hours:g} hours",
                "count": hours,
                "unitPriceExcludingVatCurrency": hourly_rate,
                "vatType": {"id": SALES_VAT_TYPE_BY_RATE[25]},
            },
        )

        invoice_value = self._create_invoice_for_order(order_id, entry_date)
        return {"status": "success", "invoice_id": invoice_value.get("id")}

    def execute(self) -> dict:
        try:
            customer = self._resolve_customer()
            if not customer:
                return {"status": "failed", "reason": "Customer not found"}

            project = self._resolve_project()
            if not project:
                return {"status": "failed", "reason": "Project not found"}

            employee = self._resolve_employee()

            if self.entities.get("hours") is not None and self.entities.get("hourlyRate") is not None:
                return self._execute_hours_flow(customer, project, employee)

            if self.entities.get("fixedPrice") is not None:
                return self._execute_fixed_price_flow(customer, project, employee)

            return {"status": "failed", "reason": "Project invoice task missing supported fields"}
        except Exception as exc:
            safe_error = str(exc).encode("ascii", "backslashreplace").decode("ascii")
            logger.error("project_invoice_handler_exception", error=safe_error, exc_info=True)
            return {"status": "failed", "reason": safe_error}
