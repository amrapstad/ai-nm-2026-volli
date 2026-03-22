import datetime
import unicodedata

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or ""))
    return normalized.encode("ascii", "ignore").decode("ascii").lower()


class ReceiptExpenseHandler(BaseHandler):
    def _resolve_department_id(self) -> int | None:
        department_name = self.entities.get("departmentName")
        if not department_name:
            return None
        department = self.find_department(name=department_name, fields="id,name")
        if department and department.get("id"):
            return int(department["id"])
        response = self.client.post("department", json={"name": department_name})
        created = response.get("value", {}) if response else {}
        return int(created["id"]) if created.get("id") else None

    def _resolve_expense_account(self, item_name: str) -> int:
        normalized = _normalize(item_name)
        search_terms: list[str]
        fallback_numbers: list[int]

        if "usb" in normalized or "hub" in normalized:
            search_terms = ["datautstyr", "it", "kontorutstyr", "kontorrekvisita", "driftsmateriale"]
            fallback_numbers = [6550, 6540, 6800]
        elif "kaffe" in normalized or "mote" in normalized:
            search_terms = ["representasjon", "bevertning", "servering", "mote", "kost"]
            fallback_numbers = [7350, 7140, 6800]
        elif "fly" in normalized:
            search_terms = ["reise", "fly", "reisekost"]
            fallback_numbers = [7140]
        else:
            search_terms = ["kontorrekvisita", "driftsmateriale", "annet"]
            fallback_numbers = [6800, 6550]

        for term in search_terms:
            account = self.find_account(name=term, fields="id,number,name")
            if account and account.get("number"):
                return int(account["number"])

        for account_number in fallback_numbers:
            account = self.find_account(number=account_number, fields="id,number,name")
            if account:
                return int(account_number)

        return fallback_numbers[0]

    def _resolve_account_payload(self, account_number: int) -> dict:
        account = self.find_account(number=account_number, fields="id,number,name")
        if account and account.get("id") is not None:
            payload = {"id": account["id"], "number": int(account_number)}
            if account.get("name"):
                payload["name"] = account["name"]
            return payload
        return {"number": int(account_number)}

    def execute(self) -> dict:
        item_name = self.entities.get("itemName") or "Receipt expense"
        amount_incl_vat = float(self.entities.get("amountInclVat") or 0.0)
        vat_amount = float(self.entities.get("vatAmount") or 0.0)
        if amount_incl_vat <= 0:
            return {"status": "failed", "reason": "No receipt amount extracted"}

        expense_amount = round(amount_incl_vat - vat_amount, 2)
        date = self.entities.get("receiptDate") or datetime.date.today().isoformat()
        expense_account = self._resolve_expense_account(item_name)
        department_id = self._resolve_department_id()

        postings = [
            {
                "date": date,
                "description": item_name,
                "account": self._resolve_account_payload(expense_account),
                "amount": expense_amount,
            }
        ]
        if vat_amount > 0:
            postings.append(
                {
                    "date": date,
                    "description": item_name,
                    "account": self._resolve_account_payload(2710),
                    "amount": vat_amount,
                }
            )
        postings.append(
            {
                "date": date,
                "description": item_name,
                "account": self._resolve_account_payload(1920),
                "amount": -amount_incl_vat,
            }
        )
        if department_id is not None:
            postings[0]["department"] = {"id": department_id}

        response = self.client.post(
            "ledger/voucher",
            json={"date": date, "description": f"Receipt expense - {item_name}", "postings": postings},
        )
        voucher_id = response.get("value", {}).get("id") if response else None
        return {"status": "success", "voucher_id": voucher_id, "expense_account": expense_account}
