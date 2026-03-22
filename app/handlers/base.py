from typing import Optional

from app.clients.tripletex import TripletexAPIError, TripletexClient
from app.logging_utils import get_logger
from app.planning.task_schema import NormalizedTask

DEFAULT_COMPANY_BANK_ACCOUNT = "15030012345"
DEFAULT_INVOICE_PAYMENT_TYPE_ID = 1
INVOICE_PAYMENT_TYPE_HINTS = ("nettbank", "bank", "manual", "cash", "kontant", "card")
DEFAULT_TRAVEL_PAYMENT_TYPE_ID = 1
logger = get_logger(__name__)


def _normalize_lookup_name(value: str | None) -> str:
    return " ".join(str(value or "").split()).casefold()


class BaseHandler:
    def __init__(self, client: TripletexClient, task: NormalizedTask):
        self.client = client
        self.task = task
        self.entities = task.entities
        self.actions = task.actions

    def execute(self) -> dict:
        raise NotImplementedError("Each handler must implement execute()")

    def find_customer(self, organization_number: str | None = None, name: str | None = None, fields: str = "id,name,organizationNumber") -> Optional[dict]:
        if organization_number:
            customer = self.client.find_first(
                "customer",
                params={"organizationNumber": organization_number, "fields": fields},
            )
            if customer:
                return customer

        if name:
            return self.client.find_first(
                "customer",
                params={"customerName": name, "fields": fields},
            )

        return None

    def find_supplier(
        self,
        organization_number: str | None = None,
        email: str | None = None,
        name: str | None = None,
        fields: str = "id,name,organizationNumber,email",
    ) -> Optional[dict]:
        if organization_number:
            supplier = self.client.find_first(
                "supplier",
                params={"organizationNumber": organization_number, "fields": fields},
            )
            if supplier:
                return supplier

        if name:
            supplier = self.client.find_first(
                "supplier",
                params={"name": name, "fields": fields},
            )
            if supplier:
                return supplier

        if email:
            return self.client.find_first(
                "supplier",
                params={"email": email, "fields": fields},
            )

        return None

    def find_employee(
        self,
        email: str | None = None,
        first_name: str | None = None,
        last_name: str | None = None,
        fields: str = "id,firstName,lastName,email",
    ) -> Optional[dict]:
        if email:
            employee = self.client.find_first(
                "employee",
                params={"email": email, "fields": fields},
            )
            if employee:
                return employee

        params: dict[str, str] = {"fields": fields}
        if first_name:
            params["firstName"] = first_name
        if last_name:
            params["lastName"] = last_name
        if len(params) > 1:
            return self.client.find_first("employee", params=params)

        return None

    def find_project(self, name: str | None = None, fields: str = "id,name,version") -> Optional[dict]:
        if not name:
            return None
        search_name = " ".join(str(name).split())
        response = self.client.get(
            "project",
            params={"name": search_name, "fields": fields, "count": 100, "sorting": "name"},
        )
        values = response.get("values", []) if response else []
        normalized_name = _normalize_lookup_name(search_name)
        for project in values:
            if _normalize_lookup_name(project.get("name")) == normalized_name:
                return project
        return None

    def find_department(self, name: str | None = None, fields: str = "id,name,departmentNumber") -> Optional[dict]:
        params = {"fields": fields}
        if name:
            params["name"] = name
        return self.client.find_first("department", params=params)

    def find_division(self, query: str | None = None, fields: str = "id,name") -> Optional[dict]:
        params = {"fields": fields}
        if query:
            params["query"] = query
        return self.client.find_first("division", params=params)

    def resolve_default_division_payload(self) -> Optional[dict]:
        division = self.find_division(fields="id,name")
        if not division or division.get("id") is None:
            return None

        payload: dict[str, object] = {"id": int(division["id"])}
        if division.get("name"):
            payload["name"] = division["name"]
        return payload

    def find_product(
        self,
        product_number: str | None = None,
        number: str | None = None,
        name: str | None = None,
        fields: str = "id,number,name",
    ) -> Optional[dict]:
        if product_number:
            product = self.client.find_first(
                "product",
                params={"productNumber": product_number, "fields": fields},
            )
            if product:
                return product

        if number:
            product = self.client.find_first(
                "product",
                params={"number": number, "fields": fields},
            )
            if product:
                return product

        if name:
            return self.client.find_first(
                "product",
                params={"name": name, "fields": fields},
            )

        return None

    def find_account(
        self,
        number: int | str | None = None,
        name: str | None = None,
        fields: str = "id,number,name,vatType",
        is_applicable_for_supplier_invoice: bool | None = None,
    ) -> Optional[dict]:
        if number is None:
            if not name:
                return None
            return self.client.find_first("ledger/account", params={"name": name, "fields": fields})

        params: dict[str, object] = {"number": str(number), "fields": fields}
        if is_applicable_for_supplier_invoice is not None:
            params["isApplicableForSupplierInvoice"] = is_applicable_for_supplier_invoice

        account = self.client.find_first("ledger/account", params=params)
        if account:
            return account

        if is_applicable_for_supplier_invoice is not None:
            fallback_params = {"number": str(number), "fields": fields}
            return self.client.find_first("ledger/account", params=fallback_params)

        return None

    def find_any_employee(self, fields: str = "id,firstName,lastName,email") -> Optional[dict]:
        return self.client.find_first("employee", params={"fields": fields})

    def list_all(self, endpoint: str, params: dict | None = None, page_size: int = 1000) -> list[dict]:
        merged_params = dict(params or {})
        items: list[dict] = []
        offset = int(merged_params.pop("from", 0))

        while True:
            page_params = {**merged_params, "from": offset, "count": page_size}
            response = self.client.get(endpoint, params=page_params)
            values = response.get("values", []) if response else []
            items.extend(values)
            if len(values) < page_size:
                break
            offset += len(values)

        return items

    def find_vat_type(
        self,
        percentage: float | int | None = None,
        type_of_vat: str | None = None,
        fields: str = "id,name,percentage",
    ) -> Optional[dict]:
        params: dict[str, object] = {"fields": fields, "count": 200}
        if type_of_vat:
            params["typeOfVat"] = type_of_vat

        response = self.client.get("ledger/vatType", params=params)
        vat_types = response.get("values", []) if response else []
        if percentage is None:
            return vat_types[0] if vat_types else None

        for vat_type in vat_types:
            if vat_type.get("percentage") == float(percentage):
                return vat_type

        return None

    def find_incoming_invoice(
        self,
        invoice_number: str | None = None,
        vendor_id: int | None = None,
    ) -> Optional[dict]:
        params: dict[str, object] = {}
        if invoice_number:
            params["invoiceNumber"] = invoice_number
        if vendor_id is not None:
            params["vendorId"] = vendor_id
        if not params:
            return None
        try:
            return self.client.find_first("incomingInvoice/search", params=params)
        except TripletexAPIError as exc:
            if exc.status_code == 403:
                logger.warning(
                    "incoming_invoice_lookup_forbidden",
                    invoice_number=invoice_number,
                    vendor_id=vendor_id,
                )
                return None
            raise

    def is_missing_company_bank_account_error(self, exc: Exception) -> bool:
        if not isinstance(exc, TripletexAPIError):
            return False
        response = exc.response or {}
        validation_messages = response.get("validationMessages") or []
        for message in validation_messages:
            text = str(message.get("message", "")).lower()
            if "bankkontonummer" in text or "bank account" in text:
                return True
        return False

    def _resolve_invoice_bank_account(self) -> Optional[dict]:
        cached_value = getattr(self, "_invoice_bank_account_account", None)
        if cached_value is not None:
            return cached_value

        fields = "id,number,name,version,isBankAccount,isInvoiceAccount,bankAccountNumber"
        account = self.find_account(number=1920, fields=fields)
        if not account:
            accounts = self.list_all(
                "ledger/account",
                params={"isBankAccount": True, "fields": fields, "sorting": "number"},
            )
            account = accounts[0] if accounts else None

        self._invoice_bank_account_account = account
        return account

    def ensure_company_bank_account(self, bank_account: str = DEFAULT_COMPANY_BANK_ACCOUNT) -> None:
        if getattr(self, "_company_bank_account_ensured", False):
            return None

        account = self._resolve_invoice_bank_account()
        if not account or account.get("id") is None:
            raise RuntimeError("Could not resolve a bank account ledger account for invoicing")

        if account.get("bankAccountNumber") == bank_account and account.get("isInvoiceAccount"):
            self._company_bank_account_ensured = True
            return None

        payload: dict[str, object] = {
            "bankAccountNumber": bank_account,
            "isInvoiceAccount": True,
        }
        if account.get("version") is not None:
            payload["version"] = account["version"]
        self.client.put(f"ledger/account/{account['id']}", json=payload)
        self._company_bank_account_ensured = True
        logger.info(
            "company_bank_account_ensured",
            bank_account=bank_account,
            account_id=account["id"],
            account_number=account.get("number"),
        )

    def post_invoice_with_bank_account_retry(self, invoice_payload: dict, params: dict | None = None) -> dict:
        request_params = dict(params or {})
        request_params.setdefault("sendToCustomer", False)
        try:
            return self.client.post("invoice", json=invoice_payload, params=request_params)
        except TripletexAPIError as exc:
            if not self.is_missing_company_bank_account_error(exc):
                raise
            self.ensure_company_bank_account()
            return self.client.post("invoice", json=invoice_payload, params=request_params)

    def resolve_invoice_payment_type_id(self) -> int:
        cached_value = getattr(self, "_invoice_payment_type_id", None)
        if cached_value is not None:
            return cached_value

        try:
            response = self.client.get(
                "invoice/paymentType",
                params={"fields": "id,description,displayName,sequence", "count": 100, "sorting": "sequence"},
            )
            payment_types = response.get("values", []) if response else []
        except Exception:
            payment_types = []

        for hint in INVOICE_PAYMENT_TYPE_HINTS:
            for payment_type in payment_types:
                description = " ".join(
                    str(payment_type.get(field, "")).lower() for field in ("displayName", "description")
                )
                if hint in description and payment_type.get("id") is not None:
                    self._invoice_payment_type_id = int(payment_type["id"])
                    return self._invoice_payment_type_id

        for payment_type in payment_types:
            if payment_type.get("id") is not None:
                self._invoice_payment_type_id = int(payment_type["id"])
                return self._invoice_payment_type_id

        self._invoice_payment_type_id = DEFAULT_INVOICE_PAYMENT_TYPE_ID
        return self._invoice_payment_type_id

    def resolve_travel_payment_type_id(self) -> int:
        cached_value = getattr(self, "_travel_payment_type_id", None)
        if cached_value is not None:
            return cached_value

        try:
            response = self.client.get(
                "travelExpense/paymentType",
                params={
                    "fields": "id,description,displayName,showOnEmployeeExpenses",
                    "showOnEmployeeExpenses": True,
                    "count": 100,
                },
            )
            payment_types = response.get("values", []) if response else []
        except Exception:
            payment_types = []

        for payment_type in payment_types:
            if payment_type.get("id") is not None:
                self._travel_payment_type_id = int(payment_type["id"])
                return self._travel_payment_type_id

        self._travel_payment_type_id = DEFAULT_TRAVEL_PAYMENT_TYPE_ID
        return self._travel_payment_type_id
