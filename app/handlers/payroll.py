import datetime
import unicodedata

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)
DEFAULT_EMPLOYEE_DATE_OF_BIRTH = "1990-01-01"

BASE_SALARY_KEYWORDS = (
    "fastlonn",
    "manedslonn",
    "month salary",
    "monthly salary",
    "base salary",
    "salary",
    "lonn",
)

BONUS_KEYWORDS = (
    "bonus",
    "prime",
    "engangsbonus",
    "engangstillegg",
    "onetimetillegg",
    "variable",
    "tillegg",
)


def _normalize(value: str) -> str:
    replacements = str.maketrans({
        "ø": "o",
        "Ø": "O",
        "å": "a",
        "Å": "A",
        "æ": "ae",
        "Æ": "AE",
    })
    value = value.translate(replacements)
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    return value.lower().strip()


class PayrollHandler(BaseHandler):
    def _create_employee(self, employee_email: str) -> dict | None:
        name = self.entities.get("employeeName", "")
        parts = [part for part in str(name).split() if part]
        first_name = parts[0] if parts else employee_email.split("@", 1)[0].split(".", 1)[0].title()
        last_name = " ".join(parts[1:]) if len(parts) > 1 else "Employee"
        employment_payload = {"startDate": datetime.date.today().replace(day=1).isoformat()}
        division = self.resolve_default_division_payload()
        if division:
            employment_payload["division"] = {"id": division["id"]}

        payload = {
            "firstName": first_name,
            "lastName": last_name,
            "email": employee_email,
            "dateOfBirth": self.entities.get("dateOfBirth") or DEFAULT_EMPLOYEE_DATE_OF_BIRTH,
            "userType": "NO_ACCESS",
            "employments": [employment_payload],
        }
        department = self.find_department(fields="id")
        if department:
            payload["department"] = {"id": department["id"]}

        response = self.client.post("employee", json=payload)
        employee = response.get("value", {})
        if employee.get("id"):
            logger.info("payroll_employee_created", employee_id=employee["id"], email=employee_email)
        return employee or None

    def _resolve_employee(self) -> dict | None:
        employee_email = self.entities.get("employeeEmail")
        if not employee_email:
            return None
        employee = self.client.find_first(
            "employee",
            params={"email": employee_email, "fields": "id,firstName,lastName,email,dateOfBirth,version"},
        )
        if employee:
            return employee
        return self._create_employee(employee_email)

    def _ensure_employee_date_of_birth(self, employee: dict) -> dict:
        if employee.get("dateOfBirth"):
            return employee

        version = employee.get("version")
        if version is None:
            refreshed = self.client.get(
                f"employee/{employee['id']}",
                params={"fields": "id,email,dateOfBirth,version"},
            ).get("value", {})
            if refreshed:
                employee = {**employee, **refreshed}
                version = employee.get("version")

        payload = {"dateOfBirth": self.entities.get("dateOfBirth") or DEFAULT_EMPLOYEE_DATE_OF_BIRTH}
        if version is not None:
            payload["version"] = version

        response = self.client.put(f"employee/{employee['id']}", json=payload)
        updated_employee = response.get("value", {}) if response else {}
        if updated_employee:
            employee = {**employee, **updated_employee}
        else:
            employee["dateOfBirth"] = payload["dateOfBirth"]
        logger.info("payroll_employee_birthdate_set", employee_id=employee["id"])
        return employee

    def _ensure_employment(self, employee_id: int) -> None:
        today = datetime.date.today()
        response = self.client.get(
            "employee/employment",
            params={"employeeId": employee_id, "fields": "id,version,startDate,endDate,division(id,name)", "count": 200},
        )
        employments = response.get("values", []) if response else []
        division = self.resolve_default_division_payload()

        for employment in employments:
            start_date = employment.get("startDate")
            end_date = employment.get("endDate")
            if start_date and start_date > today.isoformat():
                continue
            if end_date and end_date < today.isoformat():
                continue
            if division and employment.get("id") and not employment.get("division"):
                payload: dict[str, object] = {"division": {"id": division["id"]}}
                if employment.get("version") is not None:
                    payload["version"] = employment["version"]
                self.client.put(f"employee/employment/{employment['id']}", json=payload)
                logger.info(
                    "payroll_employment_division_set",
                    employee_id=employee_id,
                    employment_id=employment["id"],
                    division_id=division["id"],
                )
            return

        payload: dict[str, object] = {
            "employee": {"id": employee_id},
            "startDate": today.replace(day=1).isoformat(),
            "isMainEmployer": True,
        }
        if division:
            payload["division"] = {"id": division["id"]}

        self.client.post("employee/employment", json=payload)
        logger.info("payroll_employment_created", employee_id=employee_id)

    def _list_salary_types(self) -> list[dict]:
        response = self.client.get("salary/type", params={"fields": "id,number,name,description", "count": 200})
        return response.get("values", []) if response else []

    def _pick_salary_type(self, salary_types: list[dict], keywords: tuple[str, ...], excluded_ids: set[int] | None = None) -> dict | None:
        excluded_ids = excluded_ids or set()
        best_match = None
        best_score = -1

        for salary_type in salary_types:
            if salary_type.get("id") in excluded_ids:
                continue

            haystack = _normalize(
                " ".join(
                    str(salary_type.get(field, "")) for field in ("number", "name", "description")
                )
            )
            score = sum(1 for keyword in keywords if keyword in haystack)
            if score > best_score:
                best_score = score
                best_match = salary_type

        return best_match if best_score > 0 else None

    def execute(self) -> dict:
        employee = self._resolve_employee()
        if not employee:
            return {"status": "failed", "reason": "Employee not found for payroll task"}

        employee = self._ensure_employee_date_of_birth(employee)
        self._ensure_employment(employee["id"])

        salary_types = self._list_salary_types()
        if not salary_types:
            return {"status": "failed", "reason": "No salary types available"}

        base_salary_type = self._pick_salary_type(salary_types, BASE_SALARY_KEYWORDS)
        bonus_salary_type = self._pick_salary_type(
            salary_types,
            BONUS_KEYWORDS,
            excluded_ids={base_salary_type["id"]} if base_salary_type else set(),
        )

        if not base_salary_type:
            return {"status": "failed", "reason": "Could not identify base salary type"}
        if not bonus_salary_type:
            return {"status": "failed", "reason": "Could not identify bonus salary type"}

        today = datetime.date.today()
        payload = {
            "date": today.isoformat(),
            "year": today.year,
            "month": today.month,
            "paySlipsAvailableDate": today.isoformat(),
            "payslips": [
                {
                    "employee": {"id": employee["id"]},
                    "date": today.isoformat(),
                    "year": today.year,
                    "month": today.month,
                    "specifications": [
                        {
                            "salaryType": {"id": base_salary_type["id"]},
                            "count": 1,
                            "rate": float(self.entities["baseSalary"]),
                            "description": "Base salary",
                        },
                        {
                            "salaryType": {"id": bonus_salary_type["id"]},
                            "count": 1,
                            "rate": float(self.entities["bonusAmount"]),
                            "description": "One-time bonus",
                        },
                    ],
                }
            ],
        }

        response = self.client.post("salary/transaction", json=payload)
        transaction_id = response.get("value", {}).get("id")
        logger.info(
            "payroll_transaction_created",
            transaction_id=transaction_id,
            employee_email=self.entities.get("employeeEmail"),
            base_salary_type=base_salary_type.get("name"),
            bonus_salary_type=bonus_salary_type.get("name"),
        )
        return {"status": "success", "salary_transaction_id": transaction_id}
