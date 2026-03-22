import calendar
import datetime
from collections import defaultdict

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_ACCOUNT_NAME_HINTS = {
    1209: "Accumulated depreciation",
    1700: "Prepaid expenses",
    1720: "Prepaid expenses",
    1920: "Bank",
    2710: "Input VAT",
    2900: "Accrued salaries",
    2920: "Tax liability",
    5000: "Salary expense",
    6010: "Depreciation expense",
    6020: "Depreciation expense",
    6030: "Depreciation expense",
    8700: "Tax expense",
}


class LedgerWorkflowHandler(BaseHandler):
    def _date_range(self, year: int, month_from: int | None = None, month_to: int | None = None) -> tuple[str, str]:
        start_month = month_from or 1
        end_month = month_to or 12
        date_from = datetime.date(year, start_month, 1)
        if end_month == 12:
            date_to = datetime.date(year + 1, 1, 1)
        else:
            date_to = datetime.date(year, end_month + 1, 1)
        return date_from.isoformat(), date_to.isoformat()

    def _period_end_date(self, year: int, month: int | None = None) -> str:
        if month is None:
            return datetime.date(year, 12, 31).isoformat()
        last_day = calendar.monthrange(year, month)[1]
        return datetime.date(year, month, last_day).isoformat()

    def _list_postings(self, year: int, month_from: int | None = None, month_to: int | None = None) -> list[dict]:
        date_from, date_to = self._date_range(year, month_from, month_to)
        postings = self.list_all(
            "ledger/postingByDate",
            params={
                "dateFrom": date_from,
                "dateTo": date_to,
                "sorting": "date",
            },
        )
        account_name_hints = getattr(self, "_account_name_hints", {})
        for posting in postings:
            account_number = self._account_number(posting)
            account_name = self._account_name(posting)
            if account_number is not None and account_name:
                account_name_hints[account_number] = account_name
        self._account_name_hints = account_name_hints
        return postings

    def _account_number(self, posting: dict) -> int | None:
        account = posting.get("account")
        if isinstance(account, dict):
            number = account.get("number")
            if number is not None:
                return int(number)
        number = posting.get("accountNumber")
        return int(number) if number is not None else None

    def _account_name(self, posting: dict) -> str:
        account = posting.get("account")
        if isinstance(account, dict):
            return str(account.get("name") or account.get("displayName") or account.get("number") or "")
        return ""

    def _posting_amount(self, posting: dict) -> float:
        return float(posting.get("amount") or 0.0)

    def _voucher_id(self, posting: dict) -> int | None:
        voucher = posting.get("voucher")
        if isinstance(voucher, dict) and voucher.get("id") is not None:
            return int(voucher["id"])
        if posting.get("voucherId") is not None:
            return int(posting["voucherId"])
        return None

    def _group_vouchers(self, postings: list[dict]) -> dict[int, list[dict]]:
        grouped: dict[int, list[dict]] = defaultdict(list)
        for posting in postings:
            voucher_id = self._voucher_id(posting)
            if voucher_id is not None:
                grouped[voucher_id].append(posting)
        return grouped

    def _resolve_account_payload(self, account_number: int) -> dict:
        cache = getattr(self, "_resolved_accounts", {})
        if account_number in cache:
            return cache[account_number]

        account = self.find_account(number=account_number, fields="id,number,name")
        account_name_hints = getattr(self, "_account_name_hints", {})
        account_name = str(
            (account.get("name") if account else None)
            or account_name_hints.get(account_number)
            or DEFAULT_ACCOUNT_NAME_HINTS.get(account_number)
            or account_number
        )
        if account and account.get("id") is not None and account.get("name"):
            payload = {"id": account["id"], "number": int(account_number), "name": account_name}
        else:
            payload = {"number": int(account_number), "name": account_name}
        cache[account_number] = payload
        self._resolved_accounts = cache
        return payload

    def _posting_payload(
        self,
        account_number: int,
        amount: float,
        description: str,
        date: str,
        department_id: int | None = None,
    ) -> dict:
        payload = {
            "date": date,
            "description": description,
            "account": self._resolve_account_payload(account_number),
            "amount": round(float(amount), 2),
        }
        if department_id is not None:
            payload["department"] = {"id": int(department_id)}
        return payload

    def _create_voucher(self, date: str, description: str, postings: list[dict]) -> int | None:
        response = self.client.post(
            "ledger/voucher",
            json={"date": date, "description": description, "postings": postings},
        )
        return response.get("value", {}).get("id") if response else None

    def _find_matching_posting(self, postings: list[dict], account_number: int, amount: float) -> dict | None:
        for posting in postings:
            if self._account_number(posting) != account_number:
                continue
            if abs(abs(self._posting_amount(posting)) - float(amount)) < 0.01:
                return posting
        return None

    def _guess_default_sign(self, account_number: int) -> float:
        return 1.0 if int(account_number) >= 3000 else -1.0

    def _find_counterpart_account(self, voucher_postings: list[dict], target_account: int) -> int | None:
        ranked: list[tuple[float, int]] = []
        for posting in voucher_postings:
            account_number = self._account_number(posting)
            if account_number is None or account_number == target_account:
                continue
            ranked.append((abs(self._posting_amount(posting)), account_number))
        if not ranked:
            return None
        ranked.sort(reverse=True)
        return ranked[0][1]

    def _guess_counterpart_account_from_postings(self, postings: list[dict], target_account: int) -> int | None:
        grouped = self._group_vouchers(postings)
        scores: dict[int, float] = defaultdict(float)
        for voucher_postings in grouped.values():
            if target_account not in {self._account_number(posting) for posting in voucher_postings}:
                continue
            counterpart = self._find_counterpart_account(voucher_postings, target_account)
            if counterpart is not None:
                scores[counterpart] += sum(abs(self._posting_amount(posting)) for posting in voucher_postings)
        if not scores:
            return None
        return max(scores.items(), key=lambda item: item[1])[0]

    def _guess_prepaid_expense_account(self, postings: list[dict], prepaid_account: int) -> int | None:
        grouped = self._group_vouchers(postings)
        scores: dict[int, float] = defaultdict(float)
        for voucher_postings in grouped.values():
            if prepaid_account not in {self._account_number(posting) for posting in voucher_postings}:
                continue
            for posting in voucher_postings:
                account_number = self._account_number(posting)
                if account_number is None or account_number == prepaid_account:
                    continue
                if 3000 <= account_number < 9000:
                    scores[account_number] += abs(self._posting_amount(posting))
        if not scores:
            return None
        return max(scores.items(), key=lambda item: item[1])[0]

    def _ensure_project_manager_id(self, start_date: str) -> int | None:
        employee = self.find_any_employee(fields="id,email")
        if employee and employee.get("id"):
            return int(employee["id"])

        department = self.find_department(fields="id")
        payload = {
            "firstName": "Internal",
            "lastName": "Project Manager",
            "email": "project.manager@example.org",
            "userType": "NO_ACCESS",
            "employments": [{"startDate": start_date}],
        }
        if department and department.get("id"):
            payload["department"] = {"id": department["id"]}
        response = self.client.post("employee", json=payload)
        created = response.get("value", {}) if response else {}
        return int(created["id"]) if created.get("id") else None

    def _create_internal_project_and_activity(self, project_name: str, start_date: str) -> dict:
        project = self.find_project(name=project_name, fields="id,name")
        if not project:
            project_payload = {
                "name": project_name,
                "startDate": start_date,
                "isInternal": True,
            }
            manager_id = self._ensure_project_manager_id(start_date)
            if manager_id is not None:
                project_payload["projectManager"] = {"id": manager_id}
            response = self.client.post("project", json=project_payload)
            project = response.get("value", {}) if response else {}

        activity = self.client.find_first("activity", params={"name": project_name, "fields": "id,name"})
        if not activity:
            response = self.client.post(
                "activity",
                json={
                    "name": project_name,
                    "description": project_name,
                    "activityType": "PROJECT_GENERAL_ACTIVITY",
                    "isChargeable": False,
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
                logger.warning("project_activity_link_failed", project_name=project_name)

        return {"project_id": project.get("id"), "activity_id": activity.get("id"), "name": project_name}

    def _execute_growth_analysis(self) -> dict:
        year = int(self.entities.get("year", 2026))
        month_from = int(self.entities.get("monthFrom", 1))
        month_to = int(self.entities.get("monthTo", 2))
        postings = self._list_postings(year, month_from, month_to)

        totals: dict[tuple[int, int], float] = defaultdict(float)
        names: dict[int, str] = {}
        for posting in postings:
            account_number = self._account_number(posting)
            if account_number is None or not 3000 <= account_number < 9000:
                continue
            posting_date = posting.get("date")
            if not posting_date:
                continue
            month = int(str(posting_date)[5:7])
            if month not in (month_from, month_to):
                continue
            totals[(account_number, month)] += abs(self._posting_amount(posting))
            if account_number not in names:
                names[account_number] = self._account_name(posting) or f"Account {account_number}"

        ranked: list[tuple[float, int, str]] = []
        fallback_ranked: list[tuple[float, int, str]] = []
        for account_number, account_name in names.items():
            month_from_total = abs(totals.get((account_number, month_from), 0.0))
            month_to_total = abs(totals.get((account_number, month_to), 0.0))
            growth = month_to_total - month_from_total
            fallback_ranked.append((abs(growth), account_number, account_name))
            if growth > 0:
                ranked.append((growth, account_number, account_name))
        ranked.sort(reverse=True)
        fallback_ranked.sort(reverse=True)
        selected = ranked[:3] if ranked else fallback_ranked[:3]

        created = []
        start_date = datetime.date(year, month_to, 1).isoformat()
        for _, _, account_name in selected:
            created.append(self._create_internal_project_and_activity(account_name, start_date))

        return {"status": "success", "created": created}

    def _execute_year_end_close(self) -> dict:
        year = int(self.entities["year"])
        postings = self._list_postings(year)
        voucher_ids: list[int] = []
        closing_date = self._period_end_date(year)

        for asset in self.entities.get("assets", []):
            depreciation = round(float(asset["cost"]) / float(asset["years"]), 2)
            voucher_id = self._create_voucher(
                closing_date,
                f"Annual depreciation - {asset['name']}",
                [
                    self._posting_payload(self.entities["depreciationExpenseAccount"], depreciation, f"Depreciation {asset['name']}", closing_date),
                    self._posting_payload(self.entities["accumulatedDepreciationAccount"], -depreciation, f"Depreciation {asset['name']}", closing_date),
                ],
            )
            if voucher_id:
                voucher_ids.append(voucher_id)

        prepaid_amount = float(self.entities.get("prepaidAmount") or 0.0)
        prepaid_account = int(self.entities.get("prepaidAccount", 1700))
        prepaid_expense_account = self._guess_prepaid_expense_account(postings, prepaid_account)
        if prepaid_amount > 0 and prepaid_expense_account is not None:
            voucher_id = self._create_voucher(
                closing_date,
                "Reverse prepaid expenses",
                [
                    self._posting_payload(prepaid_expense_account, prepaid_amount, "Reverse prepaid expenses", closing_date),
                    self._posting_payload(prepaid_account, -prepaid_amount, "Reverse prepaid expenses", closing_date),
                ],
            )
            if voucher_id:
                voucher_ids.append(voucher_id)

        result_sum = 0.0
        for posting in postings:
            account_number = self._account_number(posting)
            if account_number is None or not 3000 <= account_number < 9000 or account_number == int(self.entities["taxExpenseAccount"]):
                continue
            result_sum += self._posting_amount(posting)
        taxable_result = max(-result_sum, 0.0)
        tax_amount = round(taxable_result * float(self.entities.get("taxRate", 22.0)) / 100.0, 2)
        if tax_amount > 0:
            voucher_id = self._create_voucher(
                closing_date,
                "Income tax expense",
                [
                    self._posting_payload(int(self.entities["taxExpenseAccount"]), tax_amount, "Income tax expense", closing_date),
                    self._posting_payload(int(self.entities["taxLiabilityAccount"]), -tax_amount, "Income tax expense", closing_date),
                ],
            )
            if voucher_id:
                voucher_ids.append(voucher_id)

        return {"status": "success", "voucher_ids": voucher_ids, "tax_amount": tax_amount}

    def _execute_month_end_close(self) -> dict:
        year = int(self.entities["year"])
        month = int(self.entities["month"])
        postings = self._list_postings(year, 1, month)
        voucher_ids: list[int] = []
        close_date = self._period_end_date(year, month)

        prepaid_account = int(self.entities.get("prepaidAccount", 1720))
        regularization_amount = float(self.entities.get("regularizationAmount") or 0.0)
        prepaid_expense_account = self._guess_prepaid_expense_account(postings, prepaid_account)
        if regularization_amount > 0 and prepaid_expense_account is not None:
            voucher_id = self._create_voucher(
                close_date,
                "Monthly regularization",
                [
                    self._posting_payload(prepaid_expense_account, regularization_amount, "Monthly regularization", close_date),
                    self._posting_payload(prepaid_account, -regularization_amount, "Monthly regularization", close_date),
                ],
            )
            if voucher_id:
                voucher_ids.append(voucher_id)

        depreciation_amount = round(
            float(self.entities.get("depreciationCost") or 0.0) / max(float(self.entities.get("depreciationYears") or 1.0), 1.0) / 12.0,
            2,
        )
        if depreciation_amount > 0:
            voucher_id = self._create_voucher(
                close_date,
                "Monthly depreciation",
                [
                    self._posting_payload(int(self.entities["depreciationExpenseAccount"]), depreciation_amount, "Monthly depreciation", close_date),
                    self._posting_payload(int(self.entities["accumulatedDepreciationAccount"]), -depreciation_amount, "Monthly depreciation", close_date),
                ],
            )
            if voucher_id:
                voucher_ids.append(voucher_id)

        month_postings = [posting for posting in postings if str(posting.get("date", ""))[5:7] == f"{month:02d}"]
        salary_expense_account = int(self.entities.get("salaryExpenseAccount", 5000))
        salary_payable_account = int(self.entities.get("salaryPayableAccount", 2900))
        salary_accrual_amount = round(
            sum(
                self._posting_amount(posting)
                for posting in month_postings
                if self._account_number(posting) == salary_expense_account and self._posting_amount(posting) > 0
            ),
            2,
        )
        if salary_accrual_amount > 0:
            voucher_id = self._create_voucher(
                close_date,
                "Salary accrual",
                [
                    self._posting_payload(salary_expense_account, salary_accrual_amount, "Salary accrual", close_date),
                    self._posting_payload(salary_payable_account, -salary_accrual_amount, "Salary accrual", close_date),
                ],
            )
            if voucher_id:
                voucher_ids.append(voucher_id)

        return {"status": "success", "voucher_ids": voucher_ids}

    def _execute_error_corrections(self) -> dict:
        year = int(self.entities.get("year", 2026))
        month_from = int(self.entities.get("monthFrom", 1))
        month_to = int(self.entities.get("monthTo", 2))
        correction_date = self._period_end_date(year, month_to)
        postings = self._list_postings(year, month_from, month_to)
        grouped = self._group_vouchers(postings)
        correction_ids: list[int] = []

        wrong_account = self.entities.get("wrongAccountCorrection", {})
        wrong_posting = self._find_matching_posting(postings, int(wrong_account["wrongAccount"]), float(wrong_account["amount"]))
        sign = 1.0 if wrong_posting and self._posting_amount(wrong_posting) >= 0 else self._guess_default_sign(int(wrong_account["wrongAccount"]))
        amount = float(wrong_account["amount"]) * sign
        voucher_id = self._create_voucher(
            correction_date,
            "Correct wrong expense account",
            [
                self._posting_payload(int(wrong_account["correctAccount"]), amount, "Correct wrong expense account", correction_date),
                self._posting_payload(int(wrong_account["wrongAccount"]), -amount, "Correct wrong expense account", correction_date),
            ],
        )
        if voucher_id:
            correction_ids.append(voucher_id)

        duplicate_target = self.entities.get("duplicateVoucher", {})
        duplicate_candidates: dict[tuple[tuple[int, float, int], ...], list[int]] = defaultdict(list)
        for voucher_id, voucher_postings in grouped.items():
            if not any(
                self._account_number(posting) == int(duplicate_target["account"])
                and abs(abs(self._posting_amount(posting)) - float(duplicate_target["amount"])) < 0.01
                for posting in voucher_postings
            ):
                continue
            signature = tuple(
                sorted(
                    (
                        self._account_number(posting) or 0,
                        round(abs(self._posting_amount(posting)), 2),
                        1 if self._posting_amount(posting) >= 0 else -1,
                    )
                    for posting in voucher_postings
                )
            )
            duplicate_candidates[signature].append(voucher_id)
        for voucher_ids in duplicate_candidates.values():
            if len(voucher_ids) > 1:
                voucher_to_reverse = max(voucher_ids)
                response = self.client.put(f"ledger/voucher/{voucher_to_reverse}/:reverse", params={"date": correction_date})
                reversed_voucher = response.get("value", {}) if response else {}
                correction_ids.append(reversed_voucher.get("id") or voucher_to_reverse)
                break
        else:
            fallback_voucher_ids = sorted(
                {
                    voucher_id
                    for voucher_id, voucher_postings in grouped.items()
                    if any(
                        self._account_number(posting) == int(duplicate_target["account"])
                        and abs(abs(self._posting_amount(posting)) - float(duplicate_target["amount"])) < 0.01
                        for posting in voucher_postings
                    )
                }
            )
            if len(fallback_voucher_ids) > 1:
                voucher_to_reverse = fallback_voucher_ids[-1]
                response = self.client.put(f"ledger/voucher/{voucher_to_reverse}/:reverse", params={"date": correction_date})
                reversed_voucher = response.get("value", {}) if response else {}
                correction_ids.append(reversed_voucher.get("id") or voucher_to_reverse)

        missing_vat = self.entities.get("missingVatCorrection", {})
        vat_posting = self._find_matching_posting(postings, int(missing_vat["account"]), float(missing_vat["baseAmount"]))
        sign = 1.0 if vat_posting and self._posting_amount(vat_posting) >= 0 else self._guess_default_sign(int(missing_vat["account"]))
        vat_amount = round(float(missing_vat["baseAmount"]) * float(missing_vat.get("vatRate", 25.0)) / 100.0, 2)
        voucher_id = self._create_voucher(
            correction_date,
            "Add missing VAT line",
            [
                self._posting_payload(int(missing_vat["vatAccount"]), sign * vat_amount, "Add missing VAT line", correction_date),
                self._posting_payload(int(missing_vat["account"]), -sign * vat_amount, "Add missing VAT line", correction_date),
            ],
        )
        if voucher_id:
            correction_ids.append(voucher_id)

        wrong_amount = self.entities.get("wrongAmountCorrection", {})
        wrong_amount_posting = self._find_matching_posting(postings, int(wrong_amount["account"]), float(wrong_amount["wrongAmount"]))
        voucher_postings = grouped.get(self._voucher_id(wrong_amount_posting) or -1, []) if wrong_amount_posting else []
        counterpart_account = (
            self._find_counterpart_account(voucher_postings, int(wrong_amount["account"]))
            or self._guess_counterpart_account_from_postings(postings, int(wrong_amount["account"]))
            or 1920
        )
        sign = 1.0 if wrong_amount_posting and self._posting_amount(wrong_amount_posting) >= 0 else self._guess_default_sign(int(wrong_amount["account"]))
        delta = (float(wrong_amount["correctAmount"]) - float(wrong_amount["wrongAmount"])) * sign
        if abs(delta) >= 0.01:
            voucher_id = self._create_voucher(
                correction_date,
                "Correct wrong amount",
                [
                    self._posting_payload(int(wrong_amount["account"]), delta, "Correct wrong amount", correction_date),
                    self._posting_payload(int(counterpart_account), -delta, "Correct wrong amount", correction_date),
                ],
            )
            if voucher_id:
                correction_ids.append(voucher_id)

        return {"status": "success", "correction_ids": correction_ids}

    def execute(self) -> dict:
        if self.task.task_type == "analyze_ledger_growth":
            return self._execute_growth_analysis()
        if self.task.task_type == "year_end_close":
            return self._execute_year_end_close()
        if self.task.task_type == "month_end_close":
            return self._execute_month_end_close()
        if self.task.task_type == "correct_ledger_errors":
            return self._execute_error_corrections()
        return {"status": "failed", "reason": f"Unsupported ledger workflow {self.task.task_type}"}
