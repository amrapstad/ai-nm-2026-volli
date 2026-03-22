from app.planning.api_rules import (
    INVOICE_PAYMENT_TYPE_ID,
    SALES_VAT_TYPE_BY_RATE,
    get_task_api_rule,
)
from app.planning.task_schema import TaskType


def test_invoice_rule_uses_order_flow():
    rule = get_task_api_rule(TaskType.CREATE_INVOICE)
    assert rule is not None
    assert [step.endpoint for step in rule.writes[:3]] == ["order", "order/orderline", "invoice"]


def test_project_invoice_rule_covers_project_order_and_invoice_flow():
    rule = get_task_api_rule(TaskType.CREATE_PROJECT_INVOICE)
    assert rule is not None
    endpoints = [step.endpoint for step in rule.writes]
    assert "order" in endpoints
    assert "order/orderline" in endpoints
    assert "invoice" in endpoints


def test_project_lifecycle_rule_covers_project_hours_cost_and_invoice_flow():
    rule = get_task_api_rule(TaskType.PROJECT_LIFECYCLE)
    assert rule is not None
    endpoints = [step.endpoint for step in rule.writes]
    assert "project" in endpoints
    assert "timesheet/entry" in endpoints
    assert "project/orderline" in endpoints
    assert "invoice" in endpoints


def test_project_rule_covers_customer_and_manager_resolution():
    rule = get_task_api_rule(TaskType.CREATE_PROJECT)
    assert rule is not None
    lookup_endpoints = [step.endpoint for step in rule.lookups]
    assert "customer" in lookup_endpoints
    assert "employee" in lookup_endpoints
    write_endpoints = [step.endpoint for step in rule.writes]
    assert "project" in write_endpoints


def test_supplier_invoice_rule_uses_incoming_invoice_flow_with_voucher_fallback():
    rule = get_task_api_rule(TaskType.CREATE_SUPPLIER_INVOICE)
    assert rule is not None
    lookup_endpoints = [step.endpoint for step in rule.lookups]
    assert "supplier" in lookup_endpoints
    assert "incomingInvoice/search" in lookup_endpoints
    assert "ledger/account" in lookup_endpoints
    assert "ledger/vatType" in lookup_endpoints
    write_endpoints = [step.endpoint for step in rule.writes]
    assert "incomingInvoice" in write_endpoints
    assert "ledger/voucher" in write_endpoints


def test_reverse_payment_rule_uses_voucher_reversal_flow():
    rule = get_task_api_rule(TaskType.REVERSE_PAYMENT)
    assert rule is not None
    lookup_endpoints = [step.endpoint for step in rule.lookups]
    assert "customer" in lookup_endpoints
    assert "invoice" in lookup_endpoints
    assert "invoice/{id}" in lookup_endpoints
    write_endpoints = [step.endpoint for step in rule.writes]
    assert "ledger/voucher/{id}/:reverse" in write_endpoints


def test_sales_vat_type_mapping_matches_outgoing_vat_codes():
    assert SALES_VAT_TYPE_BY_RATE == {0: 5, 15: 31, 25: 3}


def test_invoice_payment_type_rule_constant_is_stable():
    assert INVOICE_PAYMENT_TYPE_ID == 1


def test_bank_reconciliation_rule_uses_invoice_and_supplier_invoice_payment_actions():
    rule = get_task_api_rule(TaskType.RECONCILE_BANK_STATEMENT)
    assert rule is not None
    assert "invoice" in [step.endpoint for step in rule.lookups]
    assert "supplierInvoice" in [step.endpoint for step in rule.lookups]
    assert "incomingInvoice/search" in [step.endpoint for step in rule.lookups]
    assert "invoice/{id}/:payment" in [step.endpoint for step in rule.writes]
    assert "supplierInvoice/{invoiceId}/:addPayment" in [step.endpoint for step in rule.writes]
    assert "incomingInvoice/{voucherId}/addPayment" in [step.endpoint for step in rule.writes]


def test_overdue_invoice_rule_uses_fee_invoice_and_partial_payment():
    rule = get_task_api_rule(TaskType.PROCESS_OVERDUE_INVOICE)
    assert rule is not None
    assert "invoice" in [step.endpoint for step in rule.lookups]
    assert "ledger/account" in [step.endpoint for step in rule.lookups]
    assert "product" in [step.endpoint for step in rule.writes]
    assert "order" in [step.endpoint for step in rule.writes]
    assert "order/orderline" in [step.endpoint for step in rule.writes]
    assert "invoice/{id}/:send" in [step.endpoint for step in rule.writes]
    assert "invoice/{id}/:payment" in [step.endpoint for step in rule.writes]
