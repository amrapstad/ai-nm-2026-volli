import datetime

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)

# Tripletex userType enum values:
# STANDARD   – normal employee with limited access
# EXTENDED   – can be granted all entitlements  (= "kontoadministrator" / administrator)
# NO_ACCESS  – no login access
ROLE_MAP = {
    "ADMINISTRATOR": "EXTENDED",
    "ADMIN": "EXTENDED",
    "EXTENDED": "EXTENDED",
    "STANDARD": "STANDARD",
    "NO_ACCESS": "NO_ACCESS",
}


class EmployeeHandler(BaseHandler):
    def _needs_employment_side_effects(self) -> bool:
        return any(self.entities.get(field) is not None for field in ("employmentPercentage", "annualSalary"))

    def _fallback_name_from_email(self) -> tuple[str, str]:
        email = str(self.entities.get("email") or "")
        local_part = email.split("@", 1)[0]
        parts = [part for part in local_part.replace("_", ".").replace("-", ".").split(".") if part]
        if len(parts) >= 2:
            return parts[0].title(), " ".join(part.title() for part in parts[1:])
        if parts:
            return parts[0].title(), "Employee"
        return "Unknown", "Employee"

    def _resolve_department_id(self) -> int | None:
        department_id = self.entities.get("departmentId")
        if department_id:
            return int(department_id)

        department_name = self.entities.get("departmentName")
        if department_name:
            department = self.find_department(name=department_name, fields="id,name")
            if department:
                return int(department["id"])
            created = self.client.post("department", json={"name": department_name})
            created_value = created.get("value", {})
            if created_value.get("id"):
                return int(created_value["id"])

        department = self.find_department(fields="id")
        if department:
            return int(department["id"])
        return None

    def _ensure_active_employment(self, employee_id: int) -> int | None:
        start_date = self.entities.get("startDate") or datetime.date.today().isoformat()
        response = self.client.get(
            "employee/employment",
            params={"employeeId": employee_id, "fields": "id,startDate,endDate", "count": 200},
        )
        employments = response.get("values", []) if response else []
        for employment in employments:
            end_date = employment.get("endDate")
            if end_date and end_date < start_date:
                continue
            employment_id = employment.get("id")
            if employment_id:
                return int(employment_id)

        created = self.client.post(
            "employee/employment",
            json={
                "employee": {
                    "id": employee_id,
                    **({"dateOfBirth": self.entities["dateOfBirth"]} if self.entities.get("dateOfBirth") else {}),
                },
                "startDate": start_date,
                "isMainEmployer": True,
            },
        )
        created_value = created.get("value", {})
        return int(created_value["id"]) if created_value.get("id") else None

    def _sync_employment_details(self, employment_id: int) -> None:
        percentage = self.entities.get("employmentPercentage")
        annual_salary = self.entities.get("annualSalary")
        if percentage is None and annual_salary is None:
            return

        payload = {
            "employment": {"id": employment_id},
            "date": self.entities.get("startDate") or datetime.date.today().isoformat(),
            "employmentType": "ORDINARY",
            "employmentForm": "PERMANENT",
            "remunerationType": "MONTHLY_WAGE",
            "workingHoursScheme": "NOT_SHIFT",
        }
        if percentage is not None:
            payload["percentageOfFullTimeEquivalent"] = float(percentage)
        if annual_salary is not None:
            payload["annualSalary"] = float(annual_salary)

        existing = self.client.find_first(
            "employee/employment/details",
            params={"employmentId": employment_id, "fields": "id,version,date"},
        )
        if existing and existing.get("id"):
            payload["version"] = existing.get("version")
            self.client.put(f"employee/employment/details/{existing['id']}", json=payload)
            return

        self.client.post("employee/employment/details", json=payload)

    def _sync_standard_time(self, employee_id: int) -> None:
        hours_per_day = self.entities.get("hoursPerDay")
        if hours_per_day is None:
            return

        payload = {
            "employee": {"id": employee_id},
            "fromDate": self.entities.get("startDate") or datetime.date.today().isoformat(),
            "hoursPerDay": float(hours_per_day),
        }
        existing = self.client.find_first(
            "employee/standardTime",
            params={"employeeId": employee_id, "fields": "id,version,fromDate,hoursPerDay"},
        )
        if existing and existing.get("id"):
            payload["version"] = existing.get("version")
            self.client.put(f"employee/standardTime/{existing['id']}", json=payload)
            return

        self.client.post("employee/standardTime", json=payload)

    def _post_create_side_effects(self, employee_id: int) -> None:
        if self._needs_employment_side_effects():
            employment_id = self._ensure_active_employment(employee_id)
            if employment_id:
                self._sync_employment_details(employment_id)
        self._sync_standard_time(employee_id)

    def execute(self) -> dict:
        logger.info("executing_employee_handler", task_type=self.task.task_type)

        e = self.entities

        # Resolve userType: Gemini may return ADMINISTRATOR, STANDARD, etc.
        raw_user_type = e.get("userType", "STANDARD")
        user_type = ROLE_MAP.get(str(raw_user_type).upper(), "STANDARD")
        email = str(e.get("email") or "").strip()
        if not email and user_type != "NO_ACCESS":
            user_type = "NO_ACCESS"

        payload = {
            "userType": user_type,  # Required field — must not be empty
        }
        if "firstName" in e:
            payload["firstName"] = e["firstName"]
        if "lastName" in e:
            payload["lastName"] = e["lastName"]
        if email:
            payload["email"] = email
        if "phoneNumber" in e:
            payload["phoneNumber"] = e["phoneNumber"]
        if "employeeNr" in e:
            payload["employeeNr"] = e["employeeNr"]
        if "dateOfBirth" in e:
            payload["dateOfBirth"] = e["dateOfBirth"]
            
        if "startDate" in e:
            payload["employments"] = [{"startDate": e["startDate"]}]

        if not payload.get("firstName") or not payload.get("lastName"):
            fallback_first_name, fallback_last_name = self._fallback_name_from_email()
            payload["firstName"] = payload.get("firstName") or fallback_first_name
            payload["lastName"] = payload.get("lastName") or fallback_last_name

        if self.task.task_type == "create_employee":
            # Tripletex requires department.id on employee creation.
            # Fetch the first available department if not explicitly provided.
            dept_id = self._resolve_department_id()
            
            if dept_id:
                payload["department"] = {"id": dept_id}

            resp = self.client.post("employee", json=payload)
            employee_id = resp.get("value", {}).get("id")
            if employee_id:
                self._post_create_side_effects(employee_id)
            logger.info("employee_created", employee_id=employee_id, user_type=user_type)
            return {"status": "success", "employee_id": employee_id}

        elif self.task.task_type == "update_employee":
            # Find the employee first by email or name
            search_email = e.get("email")
            emp = self.find_employee(email=search_email, fields="id,firstName,lastName,email,version")
            if not emp:
                logger.warning("employee_not_found_for_update")
                return {"status": "failed", "reason": "Employee not found"}

            emp_id = emp["id"]
            # Merge version for optimistic locking
            update_payload = {**payload, "version": emp.get("version")}
            self.client.put(f"employee/{emp_id}", json=update_payload)
            return {"status": "success", "employee_id": emp_id}

        return {"status": "unhandled_task"}
