import datetime

from app.clients.tripletex import TripletexAPIError
from app.handlers.base import BaseHandler
from app.handlers.project_invoice import ProjectInvoiceHandler
from app.logging_utils import get_logger
from app.planning.task_schema import TaskType

logger = get_logger(__name__)


def _split_name(full_name: str) -> tuple[str, str]:
    parts = [part for part in str(full_name or "").strip().split() if part]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " ".join(parts[1:])


class ProjectLifecycleHandler(BaseHandler):
    def _resolve_or_create_customer(self) -> dict | None:
        customer = self.find_customer(
            organization_number=self.entities.get("organizationNumber"),
            name=self.entities.get("customerName"),
            fields="id,name,organizationNumber",
        )
        if customer:
            return customer

        payload: dict[str, object] = {"isCustomer": True}
        if self.entities.get("customerName"):
            payload["name"] = self.entities["customerName"]
        if self.entities.get("organizationNumber"):
            payload["organizationNumber"] = self.entities["organizationNumber"]
        if len(payload) == 1:
            return None

        response = self.client.post("customer", json=payload)
        return response.get("value", {}) if response else None

    def _resolve_or_create_employee(self, employee_name: str, employee_email: str, start_date: str) -> dict | None:
        employee = self.find_employee(email=employee_email, fields="id,firstName,lastName,email")
        if employee:
            return employee

        first_name, last_name = _split_name(employee_name)
        if not first_name and employee_email:
            local_part = employee_email.split("@", 1)[0].replace("_", ".")
            first_name, last_name = _split_name(local_part.replace(".", " ").title())
        if not first_name:
            return None
        if not last_name:
            last_name = "Project"

        payload: dict[str, object] = {
            "firstName": first_name,
            "lastName": last_name,
            "email": employee_email,
            "dateOfBirth": "1990-01-01",
            "userType": "NO_ACCESS",
            "employments": [{"startDate": start_date}],
        }
        department = self.find_department(fields="id")
        if department and department.get("id"):
            payload["department"] = {"id": department["id"]}

        response = self.client.post("employee", json=payload)
        return response.get("value", {}) if response else None

    def _resolve_or_create_project(self, customer: dict, manager: dict, start_date: str) -> dict | None:
        project_name = self.entities.get("projectName")
        budget_amount = self.entities.get("budgetAmount")
        project = self.find_project(name=project_name, fields="id,name")
        project_payload = {
            "name": project_name,
            "startDate": start_date,
            "customer": {"id": customer["id"]},
            "projectManager": {"id": manager["id"]},
        }
        if budget_amount is not None:
            project_payload["isFixedPrice"] = True
            project_payload["fixedprice"] = float(budget_amount)

        if project and project.get("id"):
            logger.info("project_reused_without_update", project_id=project["id"], project_name=project_name)
            return {"id": project["id"], "name": project_name}

        response = self.client.post("project", json=project_payload)
        return response.get("value", {}) if response else None

    def _resolve_or_create_activity(self, project: dict, start_date: str) -> dict | None:
        activity_name = self.entities.get("activityName") or self.entities.get("projectName") or "Project work"
        activity = self.client.find_first("activity", params={"name": activity_name, "fields": "id,name"})
        if not activity:
            response = self.client.post(
                "activity",
                json={
                    "name": activity_name,
                    "description": activity_name,
                    "activityType": "PROJECT_GENERAL_ACTIVITY",
                    "isChargeable": True,
                },
            )
            activity = response.get("value", {}) if response else {}

        if project.get("id") and activity.get("id"):
            try:
                self.client.post(
                    "project/projectActivity",
                    json={
                        "project": {"id": project["id"]},
                        "activity": {"id": activity["id"]},
                        "startDate": start_date,
                    },
                )
            except Exception:
                logger.warning("project_activity_link_failed", project_id=project.get("id"), activity_id=activity.get("id"))

        return activity or None

    def _ensure_project_participant(self, project_id: int, employee_id: int) -> None:
        try:
            self.client.post(
                "project/participant",
                json={
                    "project": {"id": project_id},
                    "employee": {"id": employee_id},
                    "adminAccess": False,
                },
            )
        except Exception:
            logger.warning("project_participant_link_failed", project_id=project_id, employee_id=employee_id)

    def _register_hours(self, project: dict, activity: dict, start_date: str) -> int:
        registered = 0
        for offset, entry in enumerate(self.entities.get("hoursEntries", [])):
            employee = self._resolve_or_create_employee(entry.get("employeeName", ""), entry.get("employeeEmail", ""), start_date)
            if not employee or not employee.get("id"):
                continue

            entry_date = (datetime.date.fromisoformat(start_date) + datetime.timedelta(days=offset)).isoformat()
            payload = {
                "employee": {"id": employee["id"]},
                "project": {"id": project["id"]},
                "activity": {"id": activity["id"]},
                "date": entry_date,
                "hours": float(entry["hours"]),
            }
            try:
                self.client.post("timesheet/entry", json=payload)
                registered += 1
            except TripletexAPIError as exc:
                if exc.status_code != 422:
                    logger.warning("timesheet_entry_failed", employee_id=employee["id"], error=str(exc))
                    continue
                self._ensure_project_participant(project["id"], employee["id"])
                try:
                    self.client.post("timesheet/entry", json=payload)
                    registered += 1
                except Exception:
                    logger.warning("timesheet_entry_retry_failed", employee_id=employee["id"], project_id=project["id"])

        return registered

    def _resolve_or_create_supplier(self) -> dict | None:
        supplier = self.find_supplier(
            organization_number=self.entities.get("supplierOrganizationNumber"),
            name=self.entities.get("supplierName"),
            fields="id,name,organizationNumber,email",
        )
        if supplier:
            return supplier

        payload: dict[str, object] = {}
        if self.entities.get("supplierName"):
            payload["name"] = self.entities["supplierName"]
        if self.entities.get("supplierOrganizationNumber"):
            payload["organizationNumber"] = self.entities["supplierOrganizationNumber"]
        if not payload:
            return None

        response = self.client.post("supplier", json=payload)
        return response.get("value", {}) if response else None

    def _register_supplier_cost(self, project: dict, start_date: str) -> bool:
        supplier_cost = self.entities.get("supplierCostAmount")
        if supplier_cost in (None, 0):
            return False

        supplier = self._resolve_or_create_supplier()
        if not supplier or not supplier.get("id"):
            return False

        self.client.post(
            "project/orderline",
            json={
                "project": {"id": project["id"]},
                "vendor": {"id": supplier["id"]},
                "description": f"Supplier cost - {self.entities.get('supplierName') or supplier.get('name')}",
                "count": 1,
                "unitCostCurrency": float(supplier_cost),
                "date": start_date,
                "isChargeable": False,
            },
        )
        return True

    def _invoice_project(self) -> dict:
        invoice_task = self.task.model_copy(deep=True)
        invoice_task.task_type = TaskType.CREATE_PROJECT_INVOICE
        invoice_task.entities = {
            "customerName": self.entities.get("customerName"),
            "organizationNumber": self.entities.get("organizationNumber"),
            "projectName": self.entities.get("projectName"),
            "managerEmail": self.entities.get("managerEmail"),
            "fixedPrice": self.entities.get("budgetAmount"),
            "invoicePercentage": 100.0,
            "date": self.entities.get("date") or datetime.date.today().isoformat(),
        }
        return ProjectInvoiceHandler(self.client, invoice_task).execute()

    def execute(self) -> dict:
        logger.info("executing_project_lifecycle_handler", task_type=self.task.task_type)

        start_date = self.entities.get("date") or datetime.date.today().isoformat()
        customer = self._resolve_or_create_customer()
        if not customer or not customer.get("id"):
            return {"status": "failed", "reason": "Customer could not be resolved for project lifecycle"}

        manager_name = self.entities.get("managerName", "")
        manager_email = self.entities.get("managerEmail", "")
        manager = self._resolve_or_create_employee(manager_name, manager_email, start_date)
        if not manager or not manager.get("id"):
            return {"status": "failed", "reason": "Project manager could not be resolved for project lifecycle"}

        project = self._resolve_or_create_project(customer, manager, start_date)
        if not project or not project.get("id"):
            return {"status": "failed", "reason": "Project could not be resolved for project lifecycle"}

        activity = self._resolve_or_create_activity(project, start_date)
        hours_registered = 0
        if activity and activity.get("id"):
            hours_registered = self._register_hours(project, activity, start_date)

        supplier_cost_registered = False
        try:
            supplier_cost_registered = self._register_supplier_cost(project, start_date)
        except Exception as exc:
            logger.warning("supplier_cost_registration_failed", project_id=project.get("id"), error=str(exc))

        invoice_result = self._invoice_project()
        if invoice_result.get("status") != "success":
            return {
                "status": "failed",
                "reason": invoice_result.get("reason", "Project invoice creation failed"),
                "project_id": project.get("id"),
                "hours_registered": hours_registered,
                "supplier_cost_registered": supplier_cost_registered,
            }

        return {
            "status": "success",
            "project_id": project.get("id"),
            "invoice_id": invoice_result.get("invoice_id"),
            "hours_registered": hours_registered,
            "supplier_cost_registered": supplier_cost_registered,
        }
