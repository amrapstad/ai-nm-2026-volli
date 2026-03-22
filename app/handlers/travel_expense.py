import datetime

from app.clients.tripletex import TripletexAPIError
from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)

class TravelExpenseHandler(BaseHandler):
    def find_entity_by_name(self, endpoint: str, value: str, field: str) -> dict | None:
        if not value:
            return None
        return self.client.find_first(endpoint, params={field: value, "fields": "id"})

    @staticmethod
    def _split_name(full_name: str) -> tuple[str, str]:
        parts = [part for part in (full_name or "").split(" ") if part]
        if not parts:
            return "", ""
        if len(parts) == 1:
            return parts[0], ""
        return parts[0], " ".join(parts[1:])

    def _resolve_employee(self) -> dict | None:
        employee_email = self.entities.get("employeeEmail", "")
        employee_name = self.entities.get("employeeName", "")
        first_name, last_name = self._split_name(employee_name)
        return self.find_employee(
            email=employee_email or None,
            first_name=first_name or None,
            last_name=last_name or None,
            fields="id,firstName,lastName,email",
        )

    def _travel_dates(self) -> tuple[str, str]:
        days = max(int(self.entities.get("perDiemDays") or 1), 1)
        return_date = datetime.date.today()
        departure_date = return_date - datetime.timedelta(days=days - 1)
        return departure_date.isoformat(), return_date.isoformat()

    def _base_payload(self, employee: dict | None) -> dict:
        title = self.entities.get("title", "Travel expense")
        destination = self.entities.get("destination") or title
        departure_date, return_date = self._travel_dates()

        payload = {
            "title": title,
            "travelDetails": {
                "purpose": title,
                "detailedJourneyDescription": title,
                "destination": destination,
                "departureDate": departure_date,
                "returnDate": return_date,
                "isForeignTravel": False,
                "isDayTrip": bool(int(self.entities.get("perDiemDays") or 1) <= 1),
            },
        }
        if employee:
            payload["employee"] = {"id": employee["id"]}
        return payload

    def _build_payload(self, employee: dict | None) -> dict:
        payload = self._base_payload(employee)
        _, return_date = self._travel_dates()
        per_diem_days = int(self.entities.get("perDiemDays") or 0)
        per_diem_rate = self.entities.get("perDiemRate")
        travel_costs = self.entities.get("travelCosts") or []
        travel_payment_type_id = self.resolve_travel_payment_type_id() if travel_costs else None

        if per_diem_days > 0 and per_diem_rate:
            per_diem_payload = {
                "location": self.entities.get("destination") or self.entities.get("title", "Travel expense"),
                "count": per_diem_days,
                "rate": per_diem_rate,
            }
            if per_diem_days > 1:
                per_diem_payload["overnightAccommodation"] = "HOTEL"
            payload["perDiemCompensations"] = [per_diem_payload]

        if travel_costs:
            payload["costs"] = [
                {
                    "comments": cost.get("comment", "Travel cost"),
                    "amountCurrencyIncVat": cost.get("amount"),
                    "paymentType": {"id": travel_payment_type_id},
                    "date": return_date,
                    "isChargeable": False,
                }
                for cost in travel_costs
                if cost.get("amount") is not None
            ]

        return payload

    def _resolve_per_diem_rate_category(self, departure_date: str) -> int | None:
        try:
            response = self.client.get(
                "travelExpense/rateCategory",
                params={
                    "type": "PER_DIEM",
                    "isValidDomestic": True,
                    "dateFrom": departure_date,
                    "count": 100,
                    "fields": "id,name,type,isValidDayTrip,isValidDomestic,isRequiresOvernightAccommodation",
                },
            )
        except Exception:
            return None

        categories = response.get("values", []) if response else []
        day_trip = int(self.entities.get("perDiemDays") or 1) <= 1
        for category in categories:
            if day_trip == bool(category.get("isValidDayTrip")) and category.get("id") is not None:
                return int(category["id"])
        for category in categories:
            if category.get("id") is not None:
                return int(category["id"])
        return None

    def _create_detail_lines(self, travel_expense_id: int) -> None:
        departure_date, return_date = self._travel_dates()
        per_diem_days = int(self.entities.get("perDiemDays") or 0)
        per_diem_rate = self.entities.get("perDiemRate")
        travel_costs = self.entities.get("travelCosts") or []

        if per_diem_days > 0 and per_diem_rate:
            per_diem_payload = {
                "travelExpense": {"id": travel_expense_id},
                "location": self.entities.get("destination") or self.entities.get("title", "Travel expense"),
                "count": per_diem_days,
                "rate": per_diem_rate,
            }
            rate_category_id = self._resolve_per_diem_rate_category(departure_date)
            if rate_category_id is not None:
                per_diem_payload["rateCategory"] = {"id": rate_category_id}
            if per_diem_days > 1:
                per_diem_payload["overnightAccommodation"] = "HOTEL"
            try:
                self.client.post("travelExpense/perDiemCompensation", json=per_diem_payload)
            except TripletexAPIError:
                logger.warning("travel_expense_per_diem_creation_failed", travel_expense_id=travel_expense_id)

        travel_payment_type_id = self.resolve_travel_payment_type_id() if travel_costs else None
        for cost in travel_costs:
            amount = cost.get("amount")
            if amount is None:
                continue
            try:
                self.client.post(
                    "travelExpense/cost",
                    json={
                        "travelExpense": {"id": travel_expense_id},
                        "comments": cost.get("comment", "Travel cost"),
                        "amountCurrencyIncVat": amount,
                        "paymentType": {"id": travel_payment_type_id},
                        "date": return_date,
                        "isChargeable": False,
                    },
                )
            except TripletexAPIError:
                logger.warning("travel_expense_cost_creation_failed", travel_expense_id=travel_expense_id, comment=cost.get("comment"))

    def execute(self) -> dict:
        action = self.task.task_type
        
        if action == "create_travel_expense":
            employee = self._resolve_employee()
            payload = self._build_payload(employee)

            try:
                res = self.client.post("travelExpense", json=payload)
            except TripletexAPIError as exc:
                if exc.status_code != 422:
                    raise
                res = self.client.post("travelExpense", json=self._base_payload(employee))
                travel_expense_id = res["value"]["id"]
                self._create_detail_lines(travel_expense_id)
                return {"status": "success", "id": travel_expense_id}

            return {"status": "success", "id": res['value']['id']}
            
        elif action == "delete_travel_expense":
            title = self.entities.get("title", "")
            if not title:
                return {"status": "error", "message": "Missing criteria to delete"}
                
            te = self.find_entity_by_name("travelExpense", title, "title")
            if not te:
                return {"status": "error", "message": "Travel expense not found"}
                
            self.client.delete(f"travelExpense/{te['id']}")
            return {"status": "success"}
            
        return {"status": "error"}
