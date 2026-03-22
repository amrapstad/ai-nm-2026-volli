import datetime

from app.clients.tripletex import TripletexAPIError
from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)


def _split_name(full_name: str) -> tuple[str, str]:
    parts = [part for part in str(full_name or "").strip().split() if part]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " ".join(parts[1:])


class ProjectHandler(BaseHandler):
    @staticmethod
    def _is_missing_project_manager_error(exc: Exception) -> bool:
        if not isinstance(exc, TripletexAPIError):
            return False
        validation_messages = (exc.response or {}).get("validationMessages") or []
        for message in validation_messages:
            if "prosjektleder" in str(message.get("message", "")).lower():
                return True
        return False

    def _resolve_customer_payload(self) -> dict | None:
        customer_name = self.entities.get("customerName")
        organization_number = self.entities.get("organizationNumber")
        if not customer_name and not organization_number:
            return None

        customer = self.find_customer(
            organization_number=organization_number,
            name=customer_name,
            fields="id,name,organizationNumber",
        )
        if customer:
            return {"id": customer["id"]}

        logger.warning(
            "customer_not_found_for_project",
            customer_name=customer_name,
            organization_number=organization_number,
        )
        customer_payload = {"isCustomer": True}
        if customer_name:
            customer_payload["name"] = customer_name
        if organization_number:
            customer_payload["organizationNumber"] = organization_number

        response = self.client.post("customer", json=customer_payload)
        customer_id = response.get("value", {}).get("id")
        return {"id": customer_id} if customer_id else None

    def _create_project_manager(self, manager_name: str, manager_email: str, start_date: str) -> dict | None:
        first_name, last_name = _split_name(manager_name)
        if not first_name:
            local_part = manager_email.split("@", 1)[0]
            guessed_parts = [part for part in local_part.replace("_", ".").split(".") if part]
            first_name = guessed_parts[0].title() if guessed_parts else "Project"
            last_name = " ".join(part.title() for part in guessed_parts[1:]) or "Manager"

        payload = {
            "firstName": first_name,
            "lastName": last_name,
            "email": manager_email,
            "userType": "NO_ACCESS",
            "employments": [{"startDate": start_date}],
        }
        department = self.find_department(fields="id")
        if department:
            payload["department"] = {"id": department["id"]}

        response = self.client.post("employee", json=payload)
        value = response.get("value", {})
        if value.get("id"):
            logger.info("project_manager_created_for_project", employee_id=value["id"], email=manager_email)
        return value or None

    def _resolve_project_manager(self, start_date: str) -> dict | None:
        manager_email = self.entities.get("managerEmail")
        if not manager_email:
            existing_employee = self.find_any_employee(fields="id,email")
            if existing_employee:
                return existing_employee
            return self._create_project_manager("Project Manager", "project.manager@example.org", start_date)

        manager = self.find_employee(email=manager_email, fields="id,email")
        if manager:
            return manager

        manager_name = self.entities.get("managerName", "")
        return self._create_project_manager(manager_name, manager_email, start_date)

    def execute(self) -> dict:
        logger.info("executing_project_handler", task_type=self.task.task_type)

        start_date = self.entities.get("startDate") or datetime.date.today().isoformat()
        payload = {"startDate": start_date}
        if "name" in self.entities:
            payload["name"] = self.entities["name"]
        if "endDate" in self.entities:
            payload["endDate"] = self.entities["endDate"]

        customer_payload = self._resolve_customer_payload()
        if customer_payload:
            payload["customer"] = customer_payload

        manager = self._resolve_project_manager(start_date)
        if manager and manager.get("id"):
            payload["projectManager"] = {"id": manager["id"]}

        if self.task.task_type == "create_project":
            try:
                resp = self.client.post("project", json=payload)
            except Exception as exc:
                if not self._is_missing_project_manager_error(exc):
                    raise
                fallback_manager = self._create_project_manager("Project Manager", "project.manager@example.org", start_date)
                if not fallback_manager or not fallback_manager.get("id"):
                    raise
                payload["projectManager"] = {"id": fallback_manager["id"]}
                resp = self.client.post("project", json=payload)
            project_id = resp.get("value", {}).get("id")
            return {"status": "success", "project_id": project_id}

        return {"status": "unhandled_task"}
