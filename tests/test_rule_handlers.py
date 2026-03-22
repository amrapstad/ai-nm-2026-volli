import base64
import datetime

import pytest

from app.clients.tripletex import TripletexAPIError
from app.handlers.base import BaseHandler, DEFAULT_COMPANY_BANK_ACCOUNT
from app.handlers.invoice import InvoiceHandler
from app.handlers.dimension_voucher import DimensionVoucherHandler
from app.handlers.employee import EmployeeHandler
from app.handlers.payroll import PayrollHandler
from app.handlers.product import ProductHandler
from app.handlers.project import ProjectHandler
from app.handlers.project_invoice import ProjectInvoiceHandler
from app.handlers.project_lifecycle import ProjectLifecycleHandler
from app.handlers.bank_reconciliation import BankReconciliationHandler
from app.handlers.ledger_workflow import LedgerWorkflowHandler
from app.handlers.receipt_expense import ReceiptExpenseHandler
from app.handlers.reminder_fee import ReminderFeeHandler
from app.handlers.reverse_payment import ReversePaymentHandler
from app.handlers.supplier_invoice import SupplierInvoiceHandler
from app.handlers.travel_expense import TravelExpenseHandler
from app.models import FileAttachment
from app.planning.task_schema import NormalizedTask, TaskType


class RecordingClient:
    def __init__(self):
        self.find_first_responses: dict[tuple[str, tuple[tuple[str, object], ...]], dict | None] = {}
        self.get_responses: dict[tuple[str, tuple[tuple[str, object], ...]], dict] = {}
        self.post_responses: dict[str, list[dict]] = {}
        self.put_responses: dict[str, list[dict]] = {}
        self.get_calls: list[tuple[str, dict]] = []
        self.post_calls: list[tuple[str, dict]] = []
        self.post_param_calls: list[tuple[str, dict]] = []
        self.put_calls: list[tuple[str, dict]] = []
        self.find_calls: list[tuple[str, dict]] = []

    @staticmethod
    def _freeze(params: dict | None) -> tuple[tuple[str, object], ...]:
        if not params:
            return ()
        return tuple(sorted(params.items()))

    def find_first(self, endpoint: str, params: dict | None = None):
        frozen = self._freeze(params)
        self.find_calls.append((endpoint, params or {}))
        response = self.find_first_responses.get((endpoint, frozen))
        if isinstance(response, Exception):
            raise response
        return response

    def get(self, endpoint: str, params: dict | None = None):
        frozen = self._freeze(params)
        self.get_calls.append((endpoint, params or {}))
        return self.get_responses.get((endpoint, frozen), {"values": []})

    def post(self, endpoint: str, json: dict | None = None, data=None, files=None, params: dict | None = None):
        self.post_calls.append((endpoint, json or {}))
        self.post_param_calls.append((endpoint, params or {}))
        responses = self.post_responses.get(endpoint, [])
        if responses:
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return {"value": {"id": 1}}

    def put(self, endpoint: str, json: dict | None = None, params: dict | None = None):
        self.put_calls.append((endpoint, json or {}, params or {}))
        responses = self.put_responses.get(endpoint, [])
        if responses:
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return {"value": {"id": 1}}


def _task(task_type: str, entities: dict) -> NormalizedTask:
    return NormalizedTask(
        task_type=task_type,
        language="en",
        entities=entities,
        actions=[],
        confidence=1.0,
        raw_reasoning_summary="test",
    )


def test_product_handler_maps_zero_vat_books_to_vat_type():
    client = RecordingClient()
    handler = ProductHandler(
        client,
        _task(
            TaskType.CREATE_PRODUCT,
            {
                "name": "Textbook",
                "number": "9036",
                "priceExcludingVatCurrency": 33950.0,
                "vatRate": 0,
            },
        ),
    )

    result = handler.execute()

    assert result["product_id"] == 1
    assert client.post_calls == [
        (
            "product",
            {
                "name": "Textbook",
                "number": "9036",
                "priceExcludingVatCurrency": 33950.0,
                "vatType": {"id": 5},
            },
        )
    ]


def test_invoice_handler_posts_invoice_without_dispatch_by_default():
    client = RecordingClient()
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("organizationNumber", "904562262")))] = {
        "id": 42,
        "name": "Sonnental GmbH",
    }
    client.post_responses["order"] = [{"value": {"id": 700}}]
    client.post_responses["order/orderline"] = [{"value": {"id": 701}}]
    client.post_responses["invoice"] = [{"value": {"id": 702}}]

    handler = InvoiceHandler(
        client,
        _task(
            TaskType.CREATE_INVOICE,
            {
                "customerName": "Sonnental GmbH",
                "organizationNumber": "904562262",
                "lineItems": [
                    {
                        "description": "Netzwerkdienst",
                        "count": 1,
                        "unitPriceExcludingVatCurrency": 9150.0,
                        "vatRate": 25,
                    }
                ],
            },
        ),
    )

    result = handler.execute()

    assert result["invoice_id"] == 702
    assert client.post_param_calls[-1] == ("invoice", {"sendToCustomer": False})
    assert client.put_calls == []

def test_invoice_handler_sends_invoice_only_after_create_when_requested():
    client = RecordingClient()
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("organizationNumber", "904562262")))] = {
        "id": 42,
        "name": "Sonnental GmbH",
    }
    client.post_responses["order"] = [{"value": {"id": 700}}]
    client.post_responses["order/orderline"] = [{"value": {"id": 701}}]
    client.post_responses["invoice"] = [{"value": {"id": 702}}]

    handler = InvoiceHandler(
        client,
        _task(
            TaskType.CREATE_INVOICE,
            {
                "customerName": "Sonnental GmbH",
                "organizationNumber": "904562262",
                "receiverEmail": "billing@example.org",
                "sendToCustomer": True,
                "lineItems": [
                    {
                        "description": "Netzwerkdienst",
                        "count": 1,
                        "unitPriceExcludingVatCurrency": 9150.0,
                        "vatRate": 25,
                    }
                ],
            },
        ),
    )

    result = handler.execute()

    assert result["invoice_id"] == 702
    assert client.post_param_calls[-1] == ("invoice", {"sendToCustomer": False})
    assert client.put_calls == [
        (
            "invoice/702/:send",
            {},
            {"sendType": "EMAIL", "overrideEmailAddress": "billing@example.org"},
        ),
    ]


def test_post_invoice_with_bank_account_retry_updates_company_then_retries():
    class DummyInvoiceRetryHandler(BaseHandler):
        def execute(self) -> dict:
            return self.post_invoice_with_bank_account_retry({"invoiceDate": "2026-03-22", "orders": [{"id": 1}]})

    client = RecordingClient()
    client.find_first_responses[(
        "ledger/account",
        (
            ("fields", "id,number,name,version,isBankAccount,isInvoiceAccount,bankAccountNumber"),
            ("number", "1920"),
        ),
    )] = {
        "id": 1920,
        "number": "1920",
        "name": "Bank",
        "version": 4,
        "isBankAccount": True,
        "isInvoiceAccount": False,
    }
    client.post_responses["invoice"] = [
        TripletexAPIError(
            "Tripletex API Error 422",
            status_code=422,
            response={
                "validationMessages": [
                    {
                        "field": None,
                        "message": "Faktura kan ikke opprettes før selskapet har registrert et bankkontonummer.",
                    }
                ]
            },
        ),
        {"value": {"id": 700}},
    ]

    result = DummyInvoiceRetryHandler(client, _task(TaskType.CREATE_INVOICE, {})).execute()

    assert result == {"value": {"id": 700}}
    assert client.put_calls[0] == (
        "ledger/account/1920",
        {"bankAccountNumber": DEFAULT_COMPANY_BANK_ACCOUNT, "isInvoiceAccount": True, "version": 4},
        {},
    )
    assert client.post_param_calls == [
        ("invoice", {"sendToCustomer": False}),
        ("invoice", {"sendToCustomer": False}),
    ]

def test_project_invoice_handler_posts_invoice_without_dispatch_by_default():
    client = RecordingClient()
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("organizationNumber", "883822684")))] = {
        "id": 42,
        "name": "Strandvik AS",
    }
    client.get_responses[("project", (("count", 100), ("fields", "id,name"), ("name", "Digital transformasjon"), ("sorting", "name")))] = {
        "values": [{"id": 70, "name": "Digital transformasjon"}]
    }
    client.find_first_responses[("employee", (("email", "jorunn.brekke@example.org"), ("fields", "id,email")))] = {
        "id": 9,
        "email": "jorunn.brekke@example.org",
    }
    client.post_responses["order"] = [{"value": {"id": 700}}]
    client.post_responses["order/orderline"] = [{"value": {"id": 701}}]
    client.post_responses["invoice"] = [{"value": {"id": 702}}]

    handler = ProjectInvoiceHandler(
        client,
        _task(
            TaskType.CREATE_PROJECT_INVOICE,
            {
                "customerName": "Strandvik AS",
                "organizationNumber": "883822684",
                "projectName": "Digital transformasjon",
                "managerEmail": "jorunn.brekke@example.org",
                "fixedPrice": 318800.0,
                "invoicePercentage": 50.0,
            },
        ),
    )

    result = handler.execute()

    assert result["invoice_id"] == 702
    assert client.put_calls == []
    assert client.post_param_calls[-1] == ("invoice", {"sendToCustomer": False})

def test_invoice_handler_registers_payment_as_prepayment_on_create():
    client = RecordingClient()
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("organizationNumber", "985301476")))] = {
        "id": 42,
        "name": "Nordlicht GmbH",
    }
    client.get_responses[("invoice/paymentType", (("count", 100), ("fields", "id,description,displayName,sequence"), ("sorting", "sequence")))] = {
        "values": [{"id": 17, "description": "Nettbank", "displayName": "Nettbank", "sequence": 1}]
    }
    client.post_responses["order"] = [{"value": {"id": 700}}]
    client.post_responses["order/orderline"] = [{"value": {"id": 701}}, {"value": {"id": 702}}]
    client.post_responses["invoice"] = [{"value": {"id": 703}}]

    handler = InvoiceHandler(
        client,
        _task(
            TaskType.CREATE_INVOICE,
            {
                "customerName": "Nordlicht GmbH",
                "organizationNumber": "985301476",
                "registerPaymentAfterCreate": True,
                "lineItems": [
                    {
                        "description": "Netzwerkdienst",
                        "productNumber": "8953",
                        "count": 1,
                        "unitPriceExcludingVatCurrency": 17750.0,
                        "vatRate": 25,
                    },
                    {
                        "description": "Wartung",
                        "productNumber": "4503",
                        "count": 1,
                        "unitPriceExcludingVatCurrency": 12300.0,
                        "vatRate": 25,
                    },
                ],
            },
        ),
    )

    result = handler.execute()

    assert result["invoice_id"] == 703
    assert client.post_calls[-1] == (
        "invoice",
        {
            "invoiceDate": datetime.date.today().isoformat(),
            "invoiceDueDate": (datetime.date.today() + datetime.timedelta(days=14)).isoformat(),
            "orders": [{"id": 700}],
        },
    )
    assert client.post_param_calls[-1] == (
        "invoice",
        {"paymentTypeId": 17, "paidAmount": 37562.5, "sendToCustomer": False},
    )
    assert client.put_calls == []


def test_project_handler_defaults_start_date_and_creates_missing_manager():
    client = RecordingClient()
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("organizationNumber", "999148387")))] = {
        "id": 42,
        "name": "Havbris AS",
    }
    client.find_first_responses[("employee", (("email", "henrik.degard@example.org"), ("fields", "id,email")))] = None
    client.find_first_responses[("department", (("fields", "id"),))] = {"id": 7}
    client.post_responses["employee"] = [{"value": {"id": 88}}]
    client.post_responses["project"] = [{"value": {"id": 99}}]

    handler = ProjectHandler(
        client,
        _task(
            TaskType.CREATE_PROJECT,
            {
                "name": "Integrasjon Havbris",
                "customerName": "Havbris AS",
                "organizationNumber": "999148387",
                "managerName": "Henrik Odegard",
                "managerEmail": "henrik.degard@example.org",
            },
        ),
    )

    result = handler.execute()

    assert result["project_id"] == 99
    today = datetime.date.today().isoformat()
    assert client.post_calls == [
        (
            "employee",
            {
                "firstName": "Henrik",
                "lastName": "Odegard",
                "email": "henrik.degard@example.org",
                "userType": "NO_ACCESS",
                "employments": [{"startDate": today}],
                "department": {"id": 7},
            },
        ),
        (
            "project",
            {
                "startDate": today,
                "name": "Integrasjon Havbris",
                "customer": {"id": 42},
                "projectManager": {"id": 88},
            },
        ),
    ]


def test_employee_handler_downgrades_to_no_access_without_email():
    client = RecordingClient()
    client.find_first_responses[("department", (("fields", "id,name"), ("name", "Okonomi")))] = {"id": 7, "name": "Okonomi"}
    client.find_first_responses[("department", (("fields", "id"),))] = {"id": 7}
    client.post_responses["employee"] = [{"value": {"id": 88}}]
    client.get_responses[("employee/employment", (("count", 200), ("employeeId", 88), ("fields", "id,startDate,endDate")))] = {
        "values": [{"id": 91, "startDate": "2026-04-01", "endDate": None}]
    }

    handler = EmployeeHandler(
        client,
        _task(
            TaskType.CREATE_EMPLOYEE,
            {
                "firstName": "Felix",
                "lastName": "Richter",
                "userType": "STANDARD",
                "dateOfBirth": "1994-02-17",
                "startDate": "2026-04-01",
                "departmentName": "Okonomi",
            },
        ),
    )

    result = handler.execute()

    assert result["employee_id"] == 88
    assert client.post_calls[0] == (
        "employee",
        {
            "userType": "NO_ACCESS",
            "firstName": "Felix",
            "lastName": "Richter",
            "dateOfBirth": "1994-02-17",
            "employments": [{"startDate": "2026-04-01"}],
            "department": {"id": 7},
        },
    )


def test_employee_handler_skips_extra_employment_post_for_simple_create():
    client = RecordingClient()
    client.find_first_responses[("department", (("fields", "id"),))] = {"id": 7}
    client.post_responses["employee"] = [{"value": {"id": 88}}]

    handler = EmployeeHandler(
        client,
        _task(
            TaskType.CREATE_EMPLOYEE,
            {
                "firstName": "Andre",
                "lastName": "Almeida",
                "email": "andre.almeida@example.org",
                "userType": "STANDARD",
                "dateOfBirth": "1992-05-30",
                "startDate": "2026-02-04",
            },
        ),
    )

    result = handler.execute()

    assert result["employee_id"] == 88
    assert [endpoint for endpoint, _payload in client.post_calls] == ["employee"]


def test_payroll_handler_creates_missing_employment_before_salary_transaction():
    client = RecordingClient()
    client.find_first_responses[("employee", (("email", "daniel.smith@example.org"), ("fields", "id,firstName,lastName,email,dateOfBirth,version")))] = {
        "id": 5,
        "email": "daniel.smith@example.org",
        "dateOfBirth": "1991-02-03",
        "version": 2,
    }
    client.find_first_responses[("division", (("fields", "id,name"),))] = {"id": 12, "name": "Oslo"}
    client.get_responses[("employee/employment", (("count", 200), ("employeeId", 5), ("fields", "id,version,startDate,endDate,division(id,name)")))] = {
        "values": []
    }
    client.get_responses[("salary/type", (("count", 200), ("fields", "id,number,name,description")))] = {
        "values": [
            {"id": 10, "name": "Monthly salary", "number": "100", "description": "Base salary"},
            {"id": 11, "name": "Bonus", "number": "200", "description": "One-time bonus"},
        ]
    }
    client.post_responses["employee/employment"] = [{"value": {"id": 77}}]
    client.post_responses["salary/transaction"] = [{"value": {"id": 55}}]

    handler = PayrollHandler(
        client,
        _task(
            TaskType.RUN_PAYROLL,
            {
                "employeeName": "Daniel Smith",
                "employeeEmail": "daniel.smith@example.org",
                "baseSalary": 54850.0,
                "bonusAmount": 6800.0,
            },
        ),
    )

    result = handler.execute()

    assert result["salary_transaction_id"] == 55
    assert client.post_calls[0][0] == "employee/employment"
    assert client.post_calls[0][1] == {
        "employee": {"id": 5},
        "startDate": datetime.date.today().replace(day=1).isoformat(),
        "isMainEmployer": True,
        "division": {"id": 12},
    }
    assert client.post_calls[1][0] == "salary/transaction"


def test_dimension_voucher_handler_uses_free_accounting_dimension_field():
    client = RecordingClient()
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6340")))] = {
        "id": 6340,
        "number": "6340",
        "name": "Lys og varme",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "1920")))] = {
        "id": 1920,
        "number": "1920",
        "name": "Bank",
    }
    client.get_responses[("ledger/accountingDimensionName", (("count", 100), ("fields", "id,dimensionName,dimensionIndex,active")))] = {
        "values": [{"id": 3, "dimensionName": "Kostsenter", "dimensionIndex": 2, "active": True}]
    }
    client.get_responses[("ledger/accountingDimensionValue/search", (("count", 100), ("dimensionIndex", 2), ("fields", "id,displayName,dimensionIndex")))] = {
        "values": [{"id": 11, "displayName": "Kundeservice", "dimensionIndex": 2}]
    }
    client.post_responses["ledger/voucher"] = [{"value": {"id": 200}}]

    handler = DimensionVoucherHandler(
        client,
        _task(
            TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER,
            {
                "dimensionName": "Kostsenter",
                "dimensionValues": ["Kundeservice"],
                "voucherAccount": 6340,
                "voucherAmount": 19850.0,
                "voucherDimensionValue": "Kundeservice",
            },
        ),
    )

    result = handler.execute()

    assert result["voucher_id"] == 200
    assert client.post_calls == [
        (
            "ledger/voucher",
            {
                "date": datetime.date.today().isoformat(),
                "description": "Voucher for dimension Kostsenter",
                "postings": [
                        {
                            "date": datetime.date.today().isoformat(),
                            "description": "Voucher for dimension Kostsenter",
                            "account": {"id": 6340, "number": 6340, "name": "Lys og varme"},
                            "amount": 19850.0,
                            "freeAccountingDimension2": {"id": 11},
                        },
                    {
                        "date": datetime.date.today().isoformat(),
                        "description": "Voucher for dimension Kostsenter",
                        "account": {"id": 1920, "number": 1920, "name": "Bank"},
                        "amount": -19850.0,
                    },
                ],
            },
        )
    ]


def test_reverse_payment_handler_reverses_negative_payment_voucher():
    client = RecordingClient()
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("organizationNumber", "937075405")))] = {
        "id": 42,
        "name": "Lumiere SARL",
    }
    client.get_responses[("invoice", (("customerId", 42), ("fields", "id,invoiceNumber,amountExcludingVatCurrency,amountOutstanding,amountOutstandingTotal,orderLines(description)"), ("invoiceDateFrom", (datetime.date.today() - datetime.timedelta(days=3650)).isoformat()), ("invoiceDateTo", (datetime.date.today() + datetime.timedelta(days=1)).isoformat())))] = {
        "values": [
            {
                "id": 700,
                "amountExcludingVatCurrency": 39100.0,
                "amountOutstandingTotal": 0.0,
                "orderLines": [{"description": "Conseil en données"}],
            }
        ]
    }
    client.get_responses[("invoice/700", (("fields", "id,voucher(id),postings(amount,date,voucher(id))"),))] = {
        "value": {
            "id": 700,
            "voucher": {"id": 800},
            "postings": [
                {"amount": 48875.0, "date": "2026-03-10", "voucher": {"id": 800}},
                {"amount": -48875.0, "date": "2026-03-11", "voucher": {"id": 900}},
            ],
        }
    }
    client.put_responses["ledger/voucher/900/:reverse"] = [{"value": {"id": 901}}]

    handler = ReversePaymentHandler(
        client,
        _task(
            TaskType.REVERSE_PAYMENT,
            {
                "organizationNumber": "937075405",
                "amount": 39100.0,
                "description": "Conseil en données",
            },
        ),
    )

    result = handler.execute()

    assert result["reversed_voucher_id"] == 901
    assert client.put_calls[-1] == (
        "ledger/voucher/900/:reverse",
        {},
        {"date": datetime.date.today().isoformat()},
    )


def test_supplier_invoice_handler_skips_duplicate_lookup_when_search_forbidden():
    client = RecordingClient()
    client.find_first_responses[("supplier", (("fields", "id,name,organizationNumber,email"), ("organizationNumber", "957733883")))] = {
        "id": 81,
        "name": "Elvdal AS",
        "organizationNumber": "957733883",
    }
    client.find_first_responses[("incomingInvoice/search", (("invoiceNumber", "INV-2026-3752"), ("vendorId", 81)))] = TripletexAPIError(
        "Tripletex API Error 403",
        status_code=403,
        response={"message": "You do not have permission to access this feature."},
    )
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("isApplicableForSupplierInvoice", True), ("number", "6590")))] = {
        "id": 501,
        "number": "6590",
        "name": "Kontortjenester",
    }
    client.get_responses[("ledger/vatType", (("count", 200), ("fields", "id,name,percentage"), ("typeOfVat", "INCOMING_INVOICE")))] = {
        "values": [{"id": 31, "percentage": 25.0, "name": "Incoming 25%"}]
    }
    client.post_responses["incomingInvoice"] = [{"value": {"voucherId": 9001, "voucherNumber": 145, "invoiceLifeCycle": "POSTED"}}]

    handler = SupplierInvoiceHandler(
        client,
        _task(
            TaskType.CREATE_SUPPLIER_INVOICE,
            {
                "supplierName": "Elvdal AS",
                "organizationNumber": "957733883",
                "invoiceNumber": "INV-2026-3752",
                "amountInclVat": 50000.0,
                "description": "kontortjenester",
                "accountNumber": 6590,
                "vatRate": 25,
            },
        ),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert result["voucher_id"] == 9001


def test_supplier_invoice_handler_falls_back_to_voucher_when_incoming_invoice_is_forbidden():
    client = RecordingClient()
    client.find_first_responses[("supplier", (("fields", "id,name,organizationNumber,email"), ("organizationNumber", "974178680")))] = {
        "id": 81,
        "name": "Solmar Lda",
        "organizationNumber": "974178680",
    }
    client.find_first_responses[("incomingInvoice/search", (("invoiceNumber", "INV-2026-6556"), ("vendorId", 81)))] = TripletexAPIError(
        "Tripletex API Error 403",
        status_code=403,
        response={"message": "You do not have permission to access this feature."},
    )
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("isApplicableForSupplierInvoice", True), ("number", "6500")))] = {
        "id": 501,
        "number": "6500",
        "name": "Kontortjenester",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6500")))] = {
        "id": 501,
        "number": "6500",
        "name": "Kontortjenester",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2710")))] = {
        "id": 2710,
        "number": "2710",
        "name": "Inngående MVA",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2400")))] = {
        "id": 2400,
        "number": "2400",
        "name": "Leverandørgjeld",
    }
    client.get_responses[("ledger/vatType", (("count", 200), ("fields", "id,name,percentage"), ("typeOfVat", "INCOMING_INVOICE")))] = {
        "values": [{"id": 31, "percentage": 25.0, "name": "Incoming 25%"}]
    }
    client.post_responses["incomingInvoice"] = [
        TripletexAPIError(
            "Tripletex API Error 403",
            status_code=403,
            response={"message": "You do not have permission to access this feature."},
        )
    ]
    client.post_responses["ledger/voucher"] = [{"value": {"id": 9101}}]

    handler = SupplierInvoiceHandler(
        client,
        _task(
            TaskType.CREATE_SUPPLIER_INVOICE,
            {
                "supplierName": "Solmar Lda",
                "organizationNumber": "974178680",
                "invoiceNumber": "INV-2026-6556",
                "amountInclVat": 50750.0,
                "description": "serviços de escritório",
                "accountNumber": 6500,
                "vatRate": 25,
            },
        ),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert result["invoice_life_cycle"] == "voucher_fallback"
    assert client.post_calls[-1] == (
        "ledger/voucher",
        {
            "date": datetime.date.today().isoformat(),
            "description": "serviços de escritório",
            "postings": [
                {
                    "date": datetime.date.today().isoformat(),
                    "description": "serviços de escritório",
                    "account": {"id": 501, "number": 6500, "name": "Kontortjenester"},
                    "amount": 40600.0,
                },
                {
                    "date": datetime.date.today().isoformat(),
                    "description": "serviços de escritório",
                    "account": {"id": 2710, "number": 2710, "name": "Inngående MVA"},
                    "amount": 10150.0,
                },
                {
                    "date": datetime.date.today().isoformat(),
                    "description": "serviços de escritório",
                    "account": {"id": 2400, "number": 2400, "name": "Leverandørgjeld"},
                    "amount": -50750.0,
                    "supplier": {"id": 81},
                },
            ],
        },
    )


def test_payment_handler_resolves_payment_type_before_registering_payment():
    from app.handlers.payment import PaymentHandler

    client = RecordingClient()
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("organizationNumber", "939648534")))] = {
        "id": 42,
        "name": "Dalheim AS",
    }
    client.get_responses[("invoice", (("customerId", 42), ("fields", "id,invoiceNumber,amount,amountExcludingVatCurrency,amountOutstanding,amountOutstandingTotal,amountCurrencyOutstanding,amountCurrencyOutstandingTotal,orderLines(description)"), ("invoiceDateFrom", (datetime.date.today() - datetime.timedelta(days=3650)).isoformat()), ("invoiceDateTo", (datetime.date.today() + datetime.timedelta(days=1)).isoformat())))] = {
        "values": [
            {
                "id": 700,
                "amountExcludingVatCurrency": 27450.0,
                "amountOutstandingTotal": 34312.5,
                "orderLines": [{"description": "Programvarelisens"}],
            }
        ]
    }
    client.get_responses[("invoice/paymentType", (("count", 100), ("fields", "id,description,displayName,sequence"), ("sorting", "sequence")))] = {
        "values": [{"id": 12, "description": "Nettbank", "displayName": "Nettbank", "sequence": 1}]
    }

    handler = PaymentHandler(
        client,
        _task(
            TaskType.REGISTER_PAYMENT,
            {
                "organizationNumber": "939648534",
                "amount": 27450.0,
                "description": "Programvarelisens",
            },
        ),
    )

    result = handler.execute()

    assert result["invoice_paid"] == 700
    assert client.put_calls[-1] == (
        "invoice/700/:payment",
        {},
        {
            "paymentDate": datetime.date.today().isoformat(),
            "paymentTypeId": 12,
            "paidAmount": 34312.5,
        },
    )


def test_payroll_handler_creates_missing_employee_with_default_date_of_birth():
    client = RecordingClient()
    client.find_first_responses[("employee", (("email", "manon.leroy@example.org"), ("fields", "id,firstName,lastName,email,dateOfBirth,version")))] = None
    client.find_first_responses[("department", (("fields", "id"),))] = {"id": 7}
    client.get_responses[("employee/employment", (("count", 200), ("employeeId", 88), ("fields", "id,startDate,endDate")))] = {"values": []}
    client.get_responses[("salary/type", (("count", 200), ("fields", "id,number,name,description")))] = {
        "values": [
            {"id": 10, "name": "Monthly salary", "number": "100", "description": "Base salary"},
            {"id": 11, "name": "Bonus", "number": "200", "description": "One-time bonus"},
        ]
    }
    client.post_responses["employee"] = [{"value": {"id": 88}}]
    client.post_responses["employee/employment"] = [{"value": {"id": 77}}]
    client.post_responses["salary/transaction"] = [{"value": {"id": 55}}]

    handler = PayrollHandler(
        client,
        _task(
            TaskType.RUN_PAYROLL,
            {
                "employeeName": "Manon Leroy",
                "employeeEmail": "manon.leroy@example.org",
                "baseSalary": 43050.0,
                "bonusAmount": 11150.0,
            },
        ),
    )

    result = handler.execute()

    assert result["salary_transaction_id"] == 55
    assert client.post_calls[0] == (
        "employee",
        {
            "firstName": "Manon",
            "lastName": "Leroy",
            "email": "manon.leroy@example.org",
            "dateOfBirth": "1990-01-01",
            "userType": "NO_ACCESS",
            "employments": [{"startDate": datetime.date.today().replace(day=1).isoformat()}],
            "department": {"id": 7},
        },
    )


def test_payroll_handler_updates_existing_employee_missing_birth_date():
    client = RecordingClient()
    client.find_first_responses[("employee", (("email", "anders.strand@example.org"), ("fields", "id,firstName,lastName,email,dateOfBirth,version")))] = {
        "id": 5,
        "email": "anders.strand@example.org",
        "dateOfBirth": None,
        "version": 4,
    }
    client.get_responses[("employee/employment", (("count", 200), ("employeeId", 5), ("fields", "id,startDate,endDate")))] = {"values": []}
    client.get_responses[("salary/type", (("count", 200), ("fields", "id,number,name,description")))] = {
        "values": [
            {"id": 10, "name": "Monthly salary", "number": "100", "description": "Base salary"},
            {"id": 11, "name": "Bonus", "number": "200", "description": "One-time bonus"},
        ]
    }
    client.put_responses["employee/5"] = [{"value": {"id": 5, "dateOfBirth": "1990-01-01", "version": 5}}]
    client.post_responses["employee/employment"] = [{"value": {"id": 77}}]
    client.post_responses["salary/transaction"] = [{"value": {"id": 55}}]

    handler = PayrollHandler(
        client,
        _task(
            TaskType.RUN_PAYROLL,
            {
                "employeeName": "Anders Strand",
                "employeeEmail": "anders.strand@example.org",
                "baseSalary": 38850.0,
                "bonusAmount": 16600.0,
            },
        ),
    )

    result = handler.execute()

    assert result["salary_transaction_id"] == 55
    assert client.put_calls[0] == ("employee/5", {"dateOfBirth": "1990-01-01", "version": 4}, {})
    assert client.post_calls[0][0] == "employee/employment"


def test_travel_expense_handler_posts_nested_per_diem_and_costs():
    client = RecordingClient()
    client.find_first_responses[("employee", (("email", "charles.harris@example.org"), ("fields", "id,firstName,lastName,email")))] = {
        "id": 18,
        "email": "charles.harris@example.org",
    }
    client.get_responses[("travelExpense/paymentType", (("count", 100), ("fields", "id,description,displayName,showOnEmployeeExpenses"), ("showOnEmployeeExpenses", True)))] = {
        "values": [{"id": 9, "description": "Employee card", "displayName": "Employee card", "showOnEmployeeExpenses": True}]
    }
    client.post_responses["travelExpense"] = [{"value": {"id": 51}}]

    handler = TravelExpenseHandler(
        client,
        _task(
            TaskType.CREATE_TRAVEL_EXPENSE,
            {
                "title": "Client visit Oslo",
                "employeeName": "Charles Harris",
                "employeeEmail": "charles.harris@example.org",
                "destination": "Oslo",
                "perDiemDays": 5,
                "perDiemRate": 800.0,
                "travelCosts": [
                    {"comment": "Flight ticket", "amount": 2300.0},
                    {"comment": "Taxi", "amount": 500.0},
                ],
            },
        ),
    )

    result = handler.execute()

    assert result["id"] == 51
    assert client.post_calls == [
        (
            "travelExpense",
            {
                "title": "Client visit Oslo",
                "employee": {"id": 18},
                "travelDetails": {
                    "purpose": "Client visit Oslo",
                    "detailedJourneyDescription": "Client visit Oslo",
                    "destination": "Oslo",
                    "departureDate": (datetime.date.today() - datetime.timedelta(days=4)).isoformat(),
                    "returnDate": datetime.date.today().isoformat(),
                    "isForeignTravel": False,
                    "isDayTrip": False,
                },
                "perDiemCompensations": [
                    {
                        "location": "Oslo",
                        "count": 5,
                        "rate": 800.0,
                        "overnightAccommodation": "HOTEL",
                    }
                ],
                "costs": [
                    {
                        "comments": "Flight ticket",
                        "amountCurrencyIncVat": 2300.0,
                        "paymentType": {"id": 9},
                        "date": datetime.date.today().isoformat(),
                        "isChargeable": False,
                    },
                    {
                        "comments": "Taxi",
                        "amountCurrencyIncVat": 500.0,
                        "paymentType": {"id": 9},
                        "date": datetime.date.today().isoformat(),
                        "isChargeable": False,
                    },
                ],
            },
        )
    ]


def test_bank_reconciliation_handler_registers_customer_and_supplier_payments():
    client = RecordingClient()
    today = datetime.date.today()
    client.find_first_responses[(
        "invoice",
        (
            ("fields", "id,invoiceNumber,amountOutstanding,amountOutstandingTotal,amountCurrencyOutstanding,amountCurrencyOutstandingTotal,amount,invoiceDueDate"),
            ("invoiceDateFrom", (today - datetime.timedelta(days=3650)).isoformat()),
            ("invoiceDateTo", (today + datetime.timedelta(days=1)).isoformat()),
            ("invoiceNumber", "1001"),
        ),
    )] = {"id": 700, "invoiceNumber": "1001"}
    client.get_responses[("invoice/paymentType", (("count", 100), ("fields", "id,description,displayName,sequence"), ("sorting", "sequence")))] = {
        "values": [{"id": 12, "description": "Nettbank", "displayName": "Nettbank", "sequence": 1}]
    }
    client.find_first_responses[("supplier", (("fields", "id,name,organizationNumber"), ("name", "Pereira Lda")))] = {
        "id": 81,
        "name": "Pereira Lda",
    }
    payment_date = "2026-01-25"
    client.get_responses[(
        "incomingInvoice/search",
        (
            ("count", 1000),
            ("fields", "voucherId,invoiceHeader(vendorId,invoiceNumber,invoiceAmount,dueDate,description)"),
            ("from", 0),
            ("invoiceDateFrom", (datetime.date.fromisoformat(payment_date) - datetime.timedelta(days=3650)).isoformat()),
            ("invoiceDateTo", (datetime.date.fromisoformat(payment_date) + datetime.timedelta(days=1)).isoformat()),
            ("sorting", "invoiceHeader.dueDate"),
            ("status", "ledger"),
            ("vendorId", 81),
        ),
    )] = {
        "values": [{"voucherId": 900, "invoiceHeader": {"invoiceAmount": 13100.0, "dueDate": "2026-01-20"}}]
    }
    client.post_responses["incomingInvoice/900/addPayment"] = [{"value": {}}]

    csv_text = (
        "Dato;Forklaring;Inn;Ut;Saldo\n"
        "2026-01-18;Innbetaling fra Costa Lda / Faktura 1001;11300.00;;111300.00\n"
        "2026-01-25;Betaling Fornecedor Pereira Lda;;-13100.00;178637.50\n"
    )
    task = _task(TaskType.RECONCILE_BANK_STATEMENT, {})
    task.files = [
        FileAttachment(
            filename="statement.csv",
            mime_type="text/csv",
            content_base64=base64.b64encode(csv_text.encode("utf-8")).decode("ascii"),
        )
    ]

    result = BankReconciliationHandler(client, task).execute()

    assert result["customer_matches"] == 1
    assert result["supplier_matches"] == 1
    assert client.put_calls[0] == (
        "invoice/700/:payment",
        {},
        {"paymentDate": "2026-01-18", "paymentTypeId": 12, "paidAmount": 11300.0},
    )
    assert client.post_calls[-1] == (
        "incomingInvoice/900/addPayment",
        {
            "amountCurrency": 13100.0,
            "paymentDate": "2026-01-25",
            "useDefaultPaymentType": True,
            "partialPayment": True,
        },
    )


def test_bank_reconciliation_handler_uses_supplier_invoice_endpoint_for_spanish_supplier_rows():
    client = RecordingClient()
    payment_date = "2026-01-28"
    client.find_first_responses[("supplier", (("fields", "id,name,organizationNumber"), ("name", "Pérez SL")))] = {
        "id": 91,
        "name": "Pérez SL",
    }
    client.get_responses[(
        "supplierInvoice",
        (
            ("count", 1000),
            ("fields", "id,invoiceNumber,amount,outstandingAmount,invoiceDueDate,supplier(id,name),voucher(id)"),
            ("from", 0),
            ("invoiceDateFrom", (datetime.date.fromisoformat(payment_date) - datetime.timedelta(days=3650)).isoformat()),
            ("invoiceDateTo", (datetime.date.fromisoformat(payment_date) + datetime.timedelta(days=1)).isoformat()),
            ("sorting", "invoiceDueDate"),
            ("supplierId", 91),
        ),
    )] = {
        "values": [{"id": 801, "amount": 19600.0, "outstandingAmount": 19600.0, "invoiceDueDate": "2026-01-25"}]
    }
    client.post_responses["supplierInvoice/801/:addPayment"] = [{"value": {}}]

    csv_text = (
        "Dato;Forklaring;Inn;Ut;Saldo\n"
        "2026-01-28;Betaling Proveedor Pérez SL;;-19600.00;196550.00\n"
    )
    task = _task(TaskType.RECONCILE_BANK_STATEMENT, {})
    task.files = [
        FileAttachment(
            filename="statement.csv",
            mime_type="text/csv",
            content_base64=base64.b64encode(csv_text.encode("utf-8")).decode("ascii"),
        )
    ]

    result = BankReconciliationHandler(client, task).execute()

    assert result["supplier_matches"] == 1
    assert client.post_param_calls[-1] == (
        "supplierInvoice/801/:addPayment",
        {
            "paymentType": 0,
            "amount": 19600.0,
            "paymentDate": "2026-01-28",
            "useDefaultPaymentType": True,
            "partialPayment": True,
        },
    )


def test_bank_reconciliation_handler_matches_customer_payment_by_name_and_amount_from_amount_column():
    client = RecordingClient()
    payment_date = "2026-01-29"
    client.find_first_responses[("customer", (("customerName", "Fischer GmbH"), ("fields", "id,name,organizationNumber")))] = {
        "id": 42,
        "name": "Fischer GmbH",
    }
    client.get_responses[(
        "invoice",
        (
            ("count", 1000),
            ("customerId", 42),
            ("fields", "id,invoiceNumber,amountOutstanding,amountOutstandingTotal,amountCurrencyOutstanding,amountCurrencyOutstandingTotal,amount,invoiceDueDate"),
            ("from", 0),
            ("invoiceDateFrom", (datetime.date.today() - datetime.timedelta(days=3650)).isoformat()),
            ("invoiceDateTo", (datetime.date.today() + datetime.timedelta(days=1)).isoformat()),
            ("sorting", "invoiceDueDate"),
        ),
    )] = {
        "values": [
            {
                "id": 777,
                "invoiceNumber": "2026-145",
                "amountOutstandingTotal": 29312.5,
                "invoiceDueDate": payment_date,
            }
        ]
    }
    client.get_responses[("invoice/paymentType", (("count", 100), ("fields", "id,description,displayName,sequence"), ("sorting", "sequence")))] = {
        "values": [{"id": 12, "description": "Nettbank", "displayName": "Nettbank", "sequence": 1}]
    }

    csv_text = (
        "Date,Description,Amount,Balance\n"
        "2026-01-29,Payment from Fischer GmbH,29312.50,501200.25\n"
    )
    task = _task(TaskType.RECONCILE_BANK_STATEMENT, {})
    task.files = [
        FileAttachment(
            filename="statement.csv",
            mime_type="text/csv",
            content_base64=base64.b64encode(csv_text.encode("utf-8")).decode("ascii"),
        )
    ]

    result = BankReconciliationHandler(client, task).execute()

    assert result["customer_matches"] == 1
    assert result["supplier_matches"] == 0
    assert client.put_calls[0] == (
        "invoice/777/:payment",
        {},
        {"paymentDate": "2026-01-29", "paymentTypeId": 12, "paidAmount": 29312.5},
    )


def test_receipt_expense_handler_books_voucher_with_department_and_vat():
    client = RecordingClient()
    client.find_first_responses[("department", (("fields", "id,name"), ("name", "Lager")))] = {"id": 44, "name": "Lager"}
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("name", "datautstyr")))] = {
        "id": 501,
        "number": "6550",
        "name": "Datautstyr",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6550")))] = {
        "id": 501,
        "number": "6550",
        "name": "Datautstyr",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2710")))] = {
        "id": 2710,
        "number": "2710",
        "name": "Inngående MVA",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "1920")))] = {
        "id": 1920,
        "number": "1920",
        "name": "Bank",
    }
    client.post_responses["ledger/voucher"] = [{"value": {"id": 901}}]

    handler = ReceiptExpenseHandler(
        client,
        _task(
            TaskType.REGISTER_RECEIPT_EXPENSE,
            {
                "itemName": "USB-hub",
                "departmentName": "Lager",
                "amountInclVat": 14550.0,
                "vatAmount": 2910.0,
                "receiptDate": "2026-02-17",
            },
        ),
    )

    result = handler.execute()

    assert result["voucher_id"] == 901
    assert client.post_calls[-1] == (
        "ledger/voucher",
        {
            "date": "2026-02-17",
            "description": "Receipt expense - USB-hub",
            "postings": [
                {
                    "date": "2026-02-17",
                    "description": "USB-hub",
                    "account": {"id": 501, "number": 6550, "name": "Datautstyr"},
                    "amount": 11640.0,
                    "department": {"id": 44},
                },
                {
                    "date": "2026-02-17",
                    "description": "USB-hub",
                    "account": {"id": 2710, "number": 2710, "name": "Inngående MVA"},
                    "amount": 2910.0,
                },
                {
                    "date": "2026-02-17",
                    "description": "USB-hub",
                    "account": {"id": 1920, "number": 1920, "name": "Bank"},
                    "amount": -14550.0,
                },
            ],
        },
    )


def test_reminder_fee_handler_creates_fee_invoice_and_registers_partial_payment():
    client = RecordingClient()
    today = datetime.date.today()
    client.get_responses[(
        "invoice",
        (
            ("fields", "id,invoiceNumber,invoiceDueDate,amountOutstanding,amountOutstandingTotal,customer(id,name,organizationNumber,email)"),
            ("invoiceDateFrom", (today - datetime.timedelta(days=3650)).isoformat()),
            ("invoiceDateTo", (today + datetime.timedelta(days=1)).isoformat()),
            ("sorting", "invoiceDueDate"),
        ),
    )] = {
        "values": [
            {
                "id": 711,
                "invoiceNumber": "1001",
                "invoiceDueDate": (today - datetime.timedelta(days=10)).isoformat(),
                "amountOutstandingTotal": 14500.0,
                "customer": {"id": 81, "name": "Cliente Uno", "email": "cliente.uno@example.org"},
            }
        ]
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "3400")))] = {
        "id": 3400,
        "number": "3400",
        "name": "Purregebyr",
    }
    client.get_responses[("invoice/paymentType", (("count", 100), ("fields", "id,description,displayName,sequence"), ("sorting", "sequence")))] = {
        "values": [{"id": 12, "description": "Nettbank", "displayName": "Nettbank", "sequence": 1}]
    }
    client.post_responses["product"] = [{"value": {"id": 901}}]
    client.post_responses["order"] = [{"value": {"id": 902}}]
    client.post_responses["order/orderline"] = [{"value": {"id": 903}}]
    client.post_responses["invoice"] = [{"value": {"id": 904}}]

    handler = ReminderFeeHandler(
        client,
        _task(TaskType.PROCESS_OVERDUE_INVOICE, {"reminderChargeAmount": 65.0, "partialPaymentAmount": 5000.0}),
    )

    result = handler.execute()

    assert result["invoice_id"] == 711
    assert result["fee_invoice_id"] == 904
    assert client.post_calls[0] == (
        "product",
        {
            "name": "Reminder fee for invoice 1001",
            "description": "Reminder fee for invoice 1001",
            "priceExcludingVatCurrency": 65.0,
            "vatType": {"id": 5},
            "account": {"id": 3400},
        },
    )
    assert client.post_calls[1] == (
        "order",
        {
            "customer": {"id": 81},
            "orderDate": today.isoformat(),
            "deliveryDate": today.isoformat(),
        },
    )
    assert client.post_calls[2] == (
        "order/orderline",
        {
            "order": {"id": 902},
            "description": "Reminder fee for invoice 1001",
            "count": 1.0,
            "unitPriceExcludingVatCurrency": 65.0,
            "vatType": {"id": 5},
            "product": {"id": 901},
        },
    )
    assert client.post_calls[3] == (
        "invoice",
        {
            "invoiceDate": today.isoformat(),
            "invoiceDueDate": (today + datetime.timedelta(days=14)).isoformat(),
            "orders": [{"id": 902}],
        },
    )
    assert client.post_param_calls[3] == ("invoice", {"sendToCustomer": False})
    assert client.put_calls[0] == (
        "invoice/904/:send",
        {},
        {"sendType": "EMAIL", "overrideEmailAddress": "cliente.uno@example.org"},
    )
    assert client.put_calls[1] == (
        "invoice/711/:payment",
        {},
        {"paymentDate": today.isoformat(), "paymentTypeId": 12, "paidAmount": 5000.0},
    )


def test_payroll_handler_sets_division_on_existing_employment_before_salary_transaction():
    client = RecordingClient()
    client.find_first_responses[("employee", (("email", "daniel.smith@example.org"), ("fields", "id,firstName,lastName,email,dateOfBirth,version")))] = {
        "id": 5,
        "email": "daniel.smith@example.org",
        "dateOfBirth": "1991-02-03",
        "version": 2,
    }
    client.find_first_responses[("division", (("fields", "id,name"),))] = {"id": 12, "name": "Oslo"}
    client.get_responses[("employee/employment", (("count", 200), ("employeeId", 5), ("fields", "id,version,startDate,endDate,division(id,name)")))] = {
        "values": [{"id": 77, "version": 4, "startDate": "2026-03-01", "endDate": None}]
    }
    client.get_responses[("salary/type", (("count", 200), ("fields", "id,number,name,description")))] = {
        "values": [
            {"id": 10, "name": "Monthly salary", "number": "100", "description": "Base salary"},
            {"id": 11, "name": "Bonus", "number": "200", "description": "One-time bonus"},
        ]
    }
    client.post_responses["salary/transaction"] = [{"value": {"id": 55}}]

    handler = PayrollHandler(
        client,
        _task(
            TaskType.RUN_PAYROLL,
            {
                "employeeName": "Daniel Smith",
                "employeeEmail": "daniel.smith@example.org",
                "baseSalary": 54850.0,
                "bonusAmount": 6800.0,
            },
        ),
    )

    result = handler.execute()

    assert result["salary_transaction_id"] == 55
    assert client.put_calls[0] == (
        "employee/employment/77",
        {"division": {"id": 12}, "version": 4},
        {},
    )


def test_supplier_invoice_voucher_fallback_avoids_manual_vat_type_on_expense_posting():
    client = RecordingClient()
    handler = SupplierInvoiceHandler(client, _task(TaskType.CREATE_SUPPLIER_INVOICE, {}))

    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6300")))] = {
        "id": 6300,
        "number": "6300",
        "name": "Office expense",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2400")))] = {
        "id": 2400,
        "number": "2400",
        "name": "Accounts payable",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2710")))] = {
        "id": 2710,
        "number": "2710",
        "name": "Input VAT",
    }
    client.post_responses["ledger/voucher"] = [{"value": {"id": 901}}]

    result = handler._post_voucher_fallback(
        "2026-03-22",
        "Supplier invoice",
        72350.0,
        6300,
        88,
        25.0,
        "INV-2026-7606",
    )

    assert result["voucher_id"] == 901
    assert client.post_calls[-1] == (
        "ledger/voucher",
        {
            "date": "2026-03-22",
            "description": "Supplier invoice",
            "vendorInvoiceNumber": "INV-2026-7606",
            "postings": [
                {
                    "date": "2026-03-22",
                    "description": "Supplier invoice",
                    "account": {"id": 6300, "number": 6300, "name": "Office expense"},
                    "amount": 57880.0,
                },
                {
                    "date": "2026-03-22",
                    "description": "Supplier invoice",
                    "account": {"id": 2710, "number": 2710, "name": "Input VAT"},
                    "amount": 14470.0,
                },
                {
                    "date": "2026-03-22",
                    "description": "Supplier invoice",
                    "account": {"id": 2400, "number": 2400, "name": "Accounts payable"},
                    "amount": -72350.0,
                    "supplier": {"id": 88},
                },
            ],
        },
    )


def test_ledger_growth_handler_creates_projects_and_activities_for_top_accounts():
    client = RecordingClient()
    client.get_responses[(
        "ledger/postingByDate",
        (("count", 1000), ("dateFrom", "2026-01-01"), ("dateTo", "2026-03-01"), ("from", 0), ("sorting", "date")),
    )] = {
        "values": [
            {"date": "2026-01-10", "amount": 1000.0, "account": {"number": "6300", "name": "Rent"}, "voucher": {"id": 1}},
            {"date": "2026-02-10", "amount": 4000.0, "account": {"number": "6300", "name": "Rent"}, "voucher": {"id": 2}},
            {"date": "2026-01-11", "amount": 500.0, "account": {"number": "6540", "name": "Equipment"}, "voucher": {"id": 3}},
            {"date": "2026-02-11", "amount": 2800.0, "account": {"number": "6540", "name": "Equipment"}, "voucher": {"id": 4}},
            {"date": "2026-01-12", "amount": 700.0, "account": {"number": "6800", "name": "Office supplies"}, "voucher": {"id": 5}},
            {"date": "2026-02-12", "amount": 2200.0, "account": {"number": "6800", "name": "Office supplies"}, "voucher": {"id": 6}},
        ]
    }
    client.find_first_responses[("employee", (("fields", "id,email"),))] = {"id": 5, "email": "manager@example.org"}
    client.post_responses["project"] = [{"value": {"id": 101}}, {"value": {"id": 102}}, {"value": {"id": 103}}]
    client.post_responses["activity"] = [{"value": {"id": 201}}, {"value": {"id": 202}}, {"value": {"id": 203}}]
    client.post_responses["project/projectActivity"] = [{"value": {"id": 301}}, {"value": {"id": 302}}, {"value": {"id": 303}}]

    handler = LedgerWorkflowHandler(
        client,
        _task(TaskType.ANALYZE_LEDGER_GROWTH, {"year": 2026, "monthFrom": 1, "monthTo": 2}),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert [call[1]["name"] for call in client.post_calls if call[0] == "project"] == ["Rent", "Equipment", "Office supplies"]


def test_ledger_growth_handler_uses_absolute_growth_for_expense_accounts():
    client = RecordingClient()
    client.get_responses[(
        "ledger/postingByDate",
        (("count", 1000), ("dateFrom", "2026-01-01"), ("dateTo", "2026-03-01"), ("from", 0), ("sorting", "date")),
    )] = {
        "values": [
            {"date": "2026-01-10", "amount": -1000.0, "account": {"number": "6300", "name": "Rent"}, "voucher": {"id": 1}},
            {"date": "2026-02-10", "amount": -4000.0, "account": {"number": "6300", "name": "Rent"}, "voucher": {"id": 2}},
            {"date": "2026-01-11", "amount": -500.0, "account": {"number": "6540", "name": "Equipment"}, "voucher": {"id": 3}},
            {"date": "2026-02-11", "amount": -2800.0, "account": {"number": "6540", "name": "Equipment"}, "voucher": {"id": 4}},
            {"date": "2026-01-12", "amount": -700.0, "account": {"number": "6800", "name": "Office supplies"}, "voucher": {"id": 5}},
            {"date": "2026-02-12", "amount": -2200.0, "account": {"number": "6800", "name": "Office supplies"}, "voucher": {"id": 6}},
        ]
    }
    client.find_first_responses[("employee", (("fields", "id,email"),))] = {"id": 5, "email": "manager@example.org"}
    client.post_responses["project"] = [{"value": {"id": 101}}, {"value": {"id": 102}}, {"value": {"id": 103}}]
    client.post_responses["activity"] = [{"value": {"id": 201}}, {"value": {"id": 202}}, {"value": {"id": 203}}]
    client.post_responses["project/projectActivity"] = [{"value": {"id": 301}}, {"value": {"id": 302}}, {"value": {"id": 303}}]

    handler = LedgerWorkflowHandler(
        client,
        _task(TaskType.ANALYZE_LEDGER_GROWTH, {"year": 2026, "monthFrom": 1, "monthTo": 2}),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert len(result["created"]) == 3


def test_ledger_growth_handler_falls_back_to_largest_absolute_delta_when_no_positive_growth():
    client = RecordingClient()
    client.get_responses[(
        "ledger/postingByDate",
        (("count", 1000), ("dateFrom", "2026-01-01"), ("dateTo", "2026-03-01"), ("from", 0), ("sorting", "date")),
    )] = {
        "values": [
            {"date": "2026-01-10", "amount": 4000.0, "account": {"number": "6300", "name": "Rent"}, "voucher": {"id": 1}},
            {"date": "2026-02-10", "amount": 1000.0, "account": {"number": "6300", "name": "Rent"}, "voucher": {"id": 2}},
            {"date": "2026-01-11", "amount": 2800.0, "account": {"number": "6540", "name": "Equipment"}, "voucher": {"id": 3}},
            {"date": "2026-02-11", "amount": 500.0, "account": {"number": "6540", "name": "Equipment"}, "voucher": {"id": 4}},
            {"date": "2026-01-12", "amount": 2200.0, "account": {"number": "6800", "name": "Office supplies"}, "voucher": {"id": 5}},
            {"date": "2026-02-12", "amount": 700.0, "account": {"number": "6800", "name": "Office supplies"}, "voucher": {"id": 6}},
        ]
    }
    client.find_first_responses[("employee", (("fields", "id,email"),))] = {"id": 5, "email": "manager@example.org"}
    client.post_responses["project"] = [{"value": {"id": 101}}, {"value": {"id": 102}}, {"value": {"id": 103}}]
    client.post_responses["activity"] = [{"value": {"id": 201}}, {"value": {"id": 202}}, {"value": {"id": 203}}]
    client.post_responses["project/projectActivity"] = [{"value": {"id": 301}}, {"value": {"id": 302}}, {"value": {"id": 303}}]

    handler = LedgerWorkflowHandler(
        client,
        _task(TaskType.ANALYZE_LEDGER_GROWTH, {"year": 2026, "monthFrom": 1, "monthTo": 2}),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert len(result["created"]) == 3


def test_ledger_correction_handler_uses_supported_posting_lookup_and_period_end_dates():
    client = RecordingClient()
    client.get_responses[(
        "ledger/postingByDate",
        (("count", 1000), ("dateFrom", "2026-01-01"), ("dateTo", "2026-03-01"), ("from", 0), ("sorting", "date")),
    )] = {
        "values": [
            {"date": "2026-01-10", "amount": 3050.0, "account": {"number": "6340", "name": "Lys og varme"}, "voucher": {"id": 1}},
            {"date": "2026-01-10", "amount": -3050.0, "account": {"number": "1920", "name": "Bank"}, "voucher": {"id": 1}},
            {"date": "2026-01-15", "amount": 1650.0, "account": {"number": "6860", "name": "Kontor"}, "voucher": {"id": 10}},
            {"date": "2026-01-15", "amount": -1650.0, "account": {"number": "1920", "name": "Bank"}, "voucher": {"id": 10}},
            {"date": "2026-01-16", "amount": 1650.0, "account": {"number": "6860", "name": "Kontor"}, "voucher": {"id": 11}},
            {"date": "2026-01-16", "amount": -1650.0, "account": {"number": "1920", "name": "Bank"}, "voucher": {"id": 11}},
            {"date": "2026-02-01", "amount": 22900.0, "account": {"number": "4500", "name": "Kjop"}, "voucher": {"id": 20}},
            {"date": "2026-02-01", "amount": -22900.0, "account": {"number": "2400", "name": "Leverandorgjeld"}, "voucher": {"id": 20}},
            {"date": "2026-02-10", "amount": 24450.0, "account": {"number": "6860", "name": "Kontor"}, "voucher": {"id": 30}},
            {"date": "2026-02-10", "amount": -24450.0, "account": {"number": "1920", "name": "Bank"}, "voucher": {"id": 30}},
        ]
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6390")))] = {
        "id": 6390,
        "number": "6390",
        "name": "Annen kostnad",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6340")))] = {
        "id": 6340,
        "number": "6340",
        "name": "Lys og varme",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2710")))] = {
        "id": 2710,
        "number": "2710",
        "name": "Inngaende MVA",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "4500")))] = {
        "id": 4500,
        "number": "4500",
        "name": "Kjop",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6860")))] = {
        "id": 6860,
        "number": "6860",
        "name": "Kontor",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "1920")))] = {
        "id": 1920,
        "number": "1920",
        "name": "Bank",
    }
    client.post_responses["ledger/voucher"] = [
        {"value": {"id": 500}},
        {"value": {"id": 501}},
        {"value": {"id": 502}},
    ]
    client.put_responses["ledger/voucher/11/:reverse"] = [{"value": {"id": 600}}]

    handler = LedgerWorkflowHandler(
        client,
        _task(
            TaskType.CORRECT_LEDGER_ERRORS,
            {
                "year": 2026,
                "monthFrom": 1,
                "monthTo": 2,
                "wrongAccountCorrection": {"wrongAccount": 6340, "correctAccount": 6390, "amount": 3050.0},
                "duplicateVoucher": {"account": 6860, "amount": 1650.0},
                "missingVatCorrection": {"account": 4500, "baseAmount": 22900.0, "vatAccount": 2710, "vatRate": 25.0},
                "wrongAmountCorrection": {"account": 6860, "wrongAmount": 24450.0, "correctAmount": 10850.0},
            },
        ),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert result["correction_ids"] == [500, 600, 501, 502]
    assert client.get_calls[0] == (
        "ledger/postingByDate",
        {"dateFrom": "2026-01-01", "dateTo": "2026-03-01", "sorting": "date", "from": 0, "count": 1000},
    )
    assert all(call[1]["date"] == "2026-02-28" for call in client.post_calls if call[0] == "ledger/voucher")
    assert client.put_calls[0] == ("ledger/voucher/11/:reverse", {}, {"date": "2026-02-28"})


def test_year_end_close_handler_uses_default_account_name_when_lookup_is_missing():
    client = RecordingClient()
    client.get_responses[(
        "ledger/postingByDate",
        (("count", 1000), ("dateFrom", "2025-01-01"), ("dateTo", "2026-01-01"), ("from", 0), ("sorting", "date")),
    )] = {
        "values": [
            {"date": "2025-02-14", "amount": 14800.0, "account": {"number": "6800", "name": "Office expense"}, "voucher": {"id": 1}},
            {"date": "2025-02-14", "amount": -14800.0, "account": {"number": "1720", "name": "Prepaid expenses"}, "voucher": {"id": 1}},
        ]
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6020")))] = {
        "id": 6020,
        "number": "6020",
        "name": "Depreciation expense",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "1209")))] = None
    client.post_responses["ledger/voucher"] = [{"value": {"id": 901}}]

    handler = LedgerWorkflowHandler(
        client,
        _task(
            TaskType.YEAR_END_CLOSE,
            {
                "year": 2025,
                "assets": [{"name": "Serverpark", "cost": 96000.0, "years": 4}],
                "depreciationExpenseAccount": 6020,
                "accumulatedDepreciationAccount": 1209,
                "prepaidAmount": 0.0,
                "taxExpenseAccount": 8700,
                "taxLiabilityAccount": 2920,
            },
        ),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert result["voucher_ids"] == [901]
    assert client.post_calls[0] == (
        "ledger/voucher",
        {
            "date": "2025-12-31",
            "description": "Annual depreciation - Serverpark",
            "postings": [
                {
                    "date": "2025-12-31",
                    "description": "Depreciation Serverpark",
                    "account": {"id": 6020, "number": 6020, "name": "Depreciation expense"},
                    "amount": 24000.0,
                },
                {
                    "date": "2025-12-31",
                    "description": "Depreciation Serverpark",
                    "account": {"number": 1209, "name": "Accumulated depreciation"},
                    "amount": -24000.0,
                },
            ],
        },
    )


def test_ledger_month_end_close_uses_non_null_account_names_for_fallback_accounts():
    client = RecordingClient()
    client.get_responses[(
        "ledger/postingByDate",
        (("count", 1000), ("dateFrom", "2026-01-01"), ("dateTo", "2026-04-01"), ("from", 0), ("sorting", "date")),
    )] = {
        "values": [
            {"date": "2026-01-10", "amount": 14800.0, "account": {"number": "6800", "name": "Office expense"}, "voucher": {"id": 1}},
            {"date": "2026-01-10", "amount": -14800.0, "account": {"number": "1720", "name": "Prepaid expenses"}, "voucher": {"id": 1}},
            {"date": "2026-03-15", "amount": 30250.0, "account": {"number": "5000", "name": "Salary expense"}, "voucher": {"id": 2}},
            {"date": "2026-03-15", "amount": -30250.0, "account": {"number": "1920", "name": "Bank"}, "voucher": {"id": 2}},
        ]
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "1720")))] = {"id": 1720, "number": "1720", "name": "Prepaid expenses"}
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6800")))] = {"id": 6800, "number": "6800", "name": "Office expense"}
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6020")))] = {"id": 6020, "number": "6020", "name": "Depreciation expense"}
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "1209")))] = {"id": 1209, "number": "1209"}
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "5000")))] = {"id": 5000, "number": "5000", "name": "Salary expense"}
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2900")))] = {"id": 2900, "number": "2900"}
    client.post_responses["ledger/voucher"] = [{"value": {"id": 801}}, {"value": {"id": 802}}, {"value": {"id": 803}}]

    handler = LedgerWorkflowHandler(
        client,
        _task(
            TaskType.MONTH_END_CLOSE,
            {
                "year": 2026,
                "month": 3,
                "regularizationAmount": 14800.0,
                "prepaidAccount": 1720,
                "depreciationCost": 98400.0,
                "depreciationYears": 8,
                "depreciationExpenseAccount": 6020,
                "accumulatedDepreciationAccount": 1209,
                "salaryExpenseAccount": 5000,
                "salaryPayableAccount": 2900,
            },
        ),
    )

    result = handler.execute()

    assert result["status"] == "success"
    depreciation_voucher = [payload for endpoint, payload in client.post_calls if endpoint == "ledger/voucher"][1]
    salary_voucher = [payload for endpoint, payload in client.post_calls if endpoint == "ledger/voucher"][2]
    assert depreciation_voucher["postings"][1]["account"]["name"] == "Accumulated depreciation"
    assert salary_voucher["postings"][1]["account"]["name"] == "Accrued salaries"


def test_ledger_correction_handler_posts_fallback_corrections_even_when_exact_postings_are_missing():
    client = RecordingClient()
    client.get_responses[(
        "ledger/postingByDate",
        (("count", 1000), ("dateFrom", "2026-01-01"), ("dateTo", "2026-03-01"), ("from", 0), ("sorting", "date")),
    )] = {
        "values": [
            {"date": "2026-01-15", "amount": 3950.0, "account": {"number": "7100", "name": "Travel"}, "voucher": {"id": 10}},
            {"date": "2026-01-15", "amount": -3950.0, "account": {"number": "1920", "name": "Bank"}, "voucher": {"id": 10}},
            {"date": "2026-01-16", "amount": 3950.0, "account": {"number": "7100", "name": "Travel"}, "voucher": {"id": 11}},
            {"date": "2026-01-16", "amount": -3950.0, "account": {"number": "1920", "name": "Bank"}, "voucher": {"id": 11}},
        ]
    }
    for number, name in (
        (6340, "Electricity"),
        (6390, "Other cost"),
        (4300, "Purchases"),
        (2710, "Input VAT"),
        (6590, "Other operating cost"),
        (1920, "Bank"),
    ):
        client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", str(number))))] = {
            "id": number,
            "number": str(number),
            "name": name,
        }
    client.post_responses["ledger/voucher"] = [{"value": {"id": 900}}, {"value": {"id": 901}}, {"value": {"id": 902}}]
    client.put_responses["ledger/voucher/11/:reverse"] = [{"value": {"id": 903}}]

    handler = LedgerWorkflowHandler(
        client,
        _task(
            TaskType.CORRECT_LEDGER_ERRORS,
            {
                "year": 2026,
                "monthFrom": 1,
                "monthTo": 2,
                "wrongAccountCorrection": {"wrongAccount": 6340, "correctAccount": 6390, "amount": 4200.0},
                "duplicateVoucher": {"account": 7100, "amount": 3950.0},
                "missingVatCorrection": {"account": 4300, "baseAmount": 14450.0, "vatAccount": 2710, "vatRate": 25.0},
                "wrongAmountCorrection": {"account": 6590, "wrongAmount": 13600.0, "correctAmount": 8700.0},
            },
        ),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert result["correction_ids"] == [900, 903, 901, 902]
    assert len([endpoint for endpoint, _payload in client.post_calls if endpoint == "ledger/voucher"]) == 3
    assert client.put_calls[0] == ("ledger/voucher/11/:reverse", {}, {"date": "2026-02-28"})


def test_project_lifecycle_handler_creates_project_registers_hours_and_invoices_budget():
    client = RecordingClient()
    today = datetime.date.today().isoformat()
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("organizationNumber", "903805021")))] = {
        "id": 41,
        "name": "Montana SL",
        "organizationNumber": "903805021",
    }
    client.find_first_responses[("employee", (("email", "ana.rodriguez@example.org"), ("fields", "id,firstName,lastName,email")))] = {
        "id": 51,
        "email": "ana.rodriguez@example.org",
    }
    client.find_first_responses[("employee", (("email", "isabel.garcia@example.org"), ("fields", "id,firstName,lastName,email")))] = None
    client.find_first_responses[("department", (("fields", "id"),))] = {"id": 7}
    client.get_responses[("project", (("count", 100), ("fields", "id,name"), ("name", "Migracion Cloud Montana"), ("sorting", "name")))] = {
        "values": []
    }
    client.find_first_responses[("supplier", (("fields", "id,name,organizationNumber,email"), ("organizationNumber", "988327581")))] = {
        "id": 81,
        "name": "Luna SL",
        "organizationNumber": "988327581",
    }
    client.find_first_responses[("activity", (("fields", "id,name"), ("name", "Migracion Cloud Montana")))] = None
    client.post_responses["employee"] = [{"value": {"id": 52}}]
    client.post_responses["project"] = [{"value": {"id": 61}}]
    client.post_responses["activity"] = [{"value": {"id": 71}}]
    client.post_responses["project/projectActivity"] = [{"value": {"id": 72}}]
    client.post_responses["timesheet/entry"] = [{"value": {"id": 73}}, {"value": {"id": 74}}]
    client.post_responses["project/orderline"] = [{"value": {"id": 75}}]
    client.find_first_responses[("customer", (("fields", "id,name,organizationNumber"), ("name", "Montana SL"), ("organizationNumber", "903805021")))] = {
        "id": 41,
        "name": "Montana SL",
        "organizationNumber": "903805021",
    }
    client.get_responses[("project", (("count", 100), ("fields", "id,name"), ("name", "Migracion Cloud Montana"), ("sorting", "name")))] = {
        "values": [{"id": 61, "name": "Migracion Cloud Montana"}]
    }
    client.find_first_responses[("employee", (("email", "ana.rodriguez@example.org"), ("fields", "id,email")))] = {
        "id": 51,
        "email": "ana.rodriguez@example.org",
    }
    client.post_responses["order"] = [{"value": {"id": 91}}]
    client.post_responses["order/orderline"] = [{"value": {"id": 92}}]
    client.post_responses["invoice"] = [{"value": {"id": 93}}]

    handler = ProjectLifecycleHandler(
        client,
        _task(
            TaskType.PROJECT_LIFECYCLE,
            {
                "projectName": "Migracion Cloud Montana",
                "customerName": "Montana SL",
                "organizationNumber": "903805021",
                "budgetAmount": 219800.0,
                "managerName": "Ana Rodriguez",
                "managerEmail": "ana.rodriguez@example.org",
                "hoursEntries": [
                    {"employeeName": "Ana Rodriguez", "employeeEmail": "ana.rodriguez@example.org", "hours": 36.0},
                    {"employeeName": "Isabel Garcia", "employeeEmail": "isabel.garcia@example.org", "hours": 69.0},
                ],
                "supplierName": "Luna SL",
                "supplierOrganizationNumber": "988327581",
                "supplierCostAmount": 46050.0,
                "date": today,
            },
        ),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert result["project_id"] == 61
    assert result["invoice_id"] == 93
    assert result["hours_registered"] == 2
    assert result["supplier_cost_registered"] is True
    assert client.put_calls == []
    assert ("project/orderline", {
        "project": {"id": 61},
        "vendor": {"id": 81},
        "description": "Supplier cost - Luna SL",
        "count": 1,
        "unitCostCurrency": 46050.0,
        "date": today,
        "isChargeable": False,
    }) in client.post_calls


def test_base_handler_find_project_requires_exact_name_match():
    client = RecordingClient()
    client.get_responses[("project", (("count", 100), ("fields", "id,name"), ("name", "Dataplattform Elvdal"), ("sorting", "name")))] = {
        "values": [
            {"id": 1, "name": "Dataplattform Elvdal - gammel"},
            {"id": 2, "name": "Dataplattform Elvdal"},
        ]
    }

    handler = BaseHandler(client, _task(TaskType.CREATE_PROJECT, {}))

    project = handler.find_project(name=" Dataplattform   Elvdal ", fields="id,name")

    assert project == {"id": 2, "name": "Dataplattform Elvdal"}


def test_supplier_invoice_handler_falls_back_to_voucher_when_incoming_invoice_is_forbidden():
    client = RecordingClient()
    client.find_first_responses[("supplier", (("fields", "id,name,organizationNumber,email"), ("organizationNumber", "974178680")))] = {
        "id": 81,
        "name": "Solmar Lda",
        "organizationNumber": "974178680",
    }
    client.find_first_responses[("incomingInvoice/search", (("invoiceNumber", "INV-2026-6556"), ("vendorId", 81)))] = TripletexAPIError(
        "Tripletex API Error 403",
        status_code=403,
        response={"message": "You do not have permission to access this feature."},
    )
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("isApplicableForSupplierInvoice", True), ("number", "6500")))] = {
        "id": 501,
        "number": "6500",
        "name": "Kontortjenester",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6500")))] = {
        "id": 501,
        "number": "6500",
        "name": "Kontortjenester",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2710")))] = {
        "id": 2710,
        "number": "2710",
        "name": "Inng\u00e5ende MVA",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2400")))] = {
        "id": 2400,
        "number": "2400",
        "name": "Leverand\u00f8rgjeld",
    }
    client.get_responses[("ledger/vatType", (("count", 200), ("fields", "id,name,percentage"), ("typeOfVat", "INCOMING_INVOICE")))] = {
        "values": [{"id": 31, "percentage": 25.0, "name": "Incoming 25%"}]
    }
    client.post_responses["incomingInvoice"] = [
        TripletexAPIError(
            "Tripletex API Error 403",
            status_code=403,
            response={"message": "You do not have permission to access this feature."},
        )
    ]
    client.post_responses["ledger/voucher"] = [{"value": {"id": 9101}}]

    handler = SupplierInvoiceHandler(
        client,
        _task(
            TaskType.CREATE_SUPPLIER_INVOICE,
            {
                "supplierName": "Solmar Lda",
                "organizationNumber": "974178680",
                "invoiceNumber": "INV-2026-6556",
                "amountInclVat": 50750.0,
                "description": "servi\u00e7os de escrit\u00f3rio",
                "accountNumber": 6500,
                "vatRate": 25,
            },
        ),
    )

    result = handler.execute()

    assert result["status"] == "success"
    assert result["invoice_life_cycle"] == "voucher_fallback"
    assert client.post_calls[-1] == (
        "ledger/voucher",
        {
            "date": datetime.date.today().isoformat(),
            "description": "servi\u00e7os de escrit\u00f3rio",
            "vendorInvoiceNumber": "INV-2026-6556",
            "postings": [
                {
                    "date": datetime.date.today().isoformat(),
                    "description": "servi\u00e7os de escrit\u00f3rio",
                    "account": {"id": 501, "number": 6500, "name": "Kontortjenester"},
                    "amount": 40600.0,
                },
                {
                    "date": datetime.date.today().isoformat(),
                    "description": "servi\u00e7os de escrit\u00f3rio",
                    "account": {"id": 2710, "number": 2710, "name": "Inng\u00e5ende MVA"},
                    "amount": 10150.0,
                },
                {
                    "date": datetime.date.today().isoformat(),
                    "description": "servi\u00e7os de escrit\u00f3rio",
                    "account": {"id": 2400, "number": 2400, "name": "Leverand\u00f8rgjeld"},
                    "amount": -50750.0,
                    "supplier": {"id": 81},
                },
            ],
        },
    )


def test_receipt_expense_handler_books_voucher_with_department_and_vat():
    client = RecordingClient()
    client.find_first_responses[("department", (("fields", "id,name"), ("name", "Lager")))] = {"id": 44, "name": "Lager"}
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("name", "datautstyr")))] = {
        "id": 501,
        "number": "6550",
        "name": "Datautstyr",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "6550")))] = {
        "id": 501,
        "number": "6550",
        "name": "Datautstyr",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "2710")))] = {
        "id": 2710,
        "number": "2710",
        "name": "Inng\u00e5ende MVA",
    }
    client.find_first_responses[("ledger/account", (("fields", "id,number,name"), ("number", "1920")))] = {
        "id": 1920,
        "number": "1920",
        "name": "Bank",
    }
    client.post_responses["ledger/voucher"] = [{"value": {"id": 901}}]

    handler = ReceiptExpenseHandler(
        client,
        _task(
            TaskType.REGISTER_RECEIPT_EXPENSE,
            {
                "itemName": "USB-hub",
                "departmentName": "Lager",
                "amountInclVat": 14550.0,
                "vatAmount": 2910.0,
                "receiptDate": "2026-02-17",
            },
        ),
    )

    result = handler.execute()

    assert result["voucher_id"] == 901
    assert client.post_calls[-1] == (
        "ledger/voucher",
        {
            "date": "2026-02-17",
            "description": "Receipt expense - USB-hub",
            "postings": [
                {
                    "date": "2026-02-17",
                    "description": "USB-hub",
                    "account": {"id": 501, "number": 6550, "name": "Datautstyr"},
                    "amount": 11640.0,
                    "department": {"id": 44},
                },
                {
                    "date": "2026-02-17",
                    "description": "USB-hub",
                    "account": {"id": 2710, "number": 2710, "name": "Inng\u00e5ende MVA"},
                    "amount": 2910.0,
                },
                {
                    "date": "2026-02-17",
                    "description": "USB-hub",
                    "account": {"id": 1920, "number": 1920, "name": "Bank"},
                    "amount": -14550.0,
                },
            ],
        },
    )
