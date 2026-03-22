from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional, Union
from typing import Literal

class TaskType:
    CREATE_EMPLOYEE = "create_employee"
    UPDATE_EMPLOYEE = "update_employee"
    CREATE_CUSTOMER = "create_customer"
    UPDATE_CUSTOMER = "update_customer"
    CREATE_PRODUCT = "create_product"
    CREATE_DEPARTMENT = "create_department"
    CREATE_PROJECT = "create_project"
    CREATE_INVOICE = "create_invoice"
    CREATE_TRAVEL_EXPENSE = "create_travel_expense"
    DELETE_TRAVEL_EXPENSE = "delete_travel_expense"
    CREATE_VOUCHER = "create_voucher"
    CREATE_CUSTOM_DIMENSION_VOUCHER = "create_custom_dimension_voucher"
    REGISTER_PAYMENT = "register_payment"
    REVERSE_PAYMENT = "reverse_payment"
    RUN_PAYROLL = "run_payroll"
    ISSUE_CREDIT_NOTE = "issue_credit_note"
    CREATE_PROJECT_INVOICE = "create_project_invoice"
    CREATE_SUPPLIER = "create_supplier"
    CREATE_SUPPLIER_INVOICE = "create_supplier_invoice"
    PROJECT_LIFECYCLE = "project_lifecycle"
    RECONCILE_BANK_STATEMENT = "reconcile_bank_statement"
    ANALYZE_LEDGER_GROWTH = "analyze_ledger_growth"
    YEAR_END_CLOSE = "year_end_close"
    MONTH_END_CLOSE = "month_end_close"
    CORRECT_LEDGER_ERRORS = "correct_ledger_errors"
    REGISTER_RECEIPT_EXPENSE = "register_receipt_expense"
    PROCESS_OVERDUE_INVOICE = "process_overdue_invoice"
    UNKNOWN = "unknown"
    
TaskTypeLiteral = Literal[
    "create_employee", "update_employee", "create_customer", "update_customer",
    "create_product", "create_department", "create_project", "create_invoice",
    "create_travel_expense", "delete_travel_expense", "create_voucher", 
    "create_custom_dimension_voucher", "register_payment", "reverse_payment", "run_payroll",
    "issue_credit_note", "create_project_invoice", "create_supplier", "create_supplier_invoice",
    "project_lifecycle", "reconcile_bank_statement", "analyze_ledger_growth", "year_end_close", "month_end_close",
    "correct_ledger_errors", "register_receipt_expense", "process_overdue_invoice", "unknown"
]

class NormalizedTask(BaseModel):
    task_type: TaskTypeLiteral
    language: str = Field(description="Detected language of the prompt (e.g. 'no', 'en')")
    entities: Union[Dict[str, Any], List[Dict[str, Any]]] = Field(description="Extracted entities like names, emails, amounts")
    actions: List[str] = Field(description="High level actions to take")
    constraints: Dict[str, Any] = Field(default_factory=dict, description="Any hard constraints")
    confidence: float = Field(description="0.0 to 1.0 confidence score")
    missing_fields: List[str] = Field(default_factory=list)
    raw_reasoning_summary: str = Field(description="Short summary of how the LLM interpreted the task")
    raw_prompt: Optional[str] = Field(default=None, description="The original raw prompt used for Agentic tracing")
    files: Any = Field(default=None, description="Raw file attachments from request")
