from app.models import SolveRequest
from app.clients.tripletex import TripletexClient
from app.files.attachment_reader import parse_attachments
from app.llm.gemini_parser import parse_task_with_gemini
from app.planning.api_rules import get_task_api_rule
from app.planning.normalization import refine_task
from app.planning.task_schema import TaskType
from app.logging_utils import get_logger

logger = get_logger(__name__)

def process_task(payload: SolveRequest):
    """
    Main pipeline:
    1. Parse files
    2. Call LLM for structured intent
    3. Normalize output
    4. Route to specific handler
    5. Execute
    """
    file_text = parse_attachments(payload.files)
    raw_task = parse_task_with_gemini(payload.prompt, file_text)
    task = refine_task(raw_task)
    api_rule = get_task_api_rule(task.task_type)
    if api_rule:
        logger.info(
            "api_rule_selected",
            task_type=task.task_type,
            summary=api_rule.summary,
            lookups=[f"{step.method} {step.endpoint}" for step in api_rule.lookups],
            writes=[f"{step.method} {step.endpoint}" for step in api_rule.writes],
        )
    
    creds = payload.tripletex_credentials
    client = TripletexClient(base_url=creds.base_url, session_token=creds.session_token)
    
    # Lazy imports to avoid circular deps
    from app.handlers.employee import EmployeeHandler
    from app.handlers.customer import CustomerHandler
    from app.handlers.product import ProductHandler
    from app.handlers.project import ProjectHandler
    from app.handlers.department import DepartmentHandler
    from app.handlers.invoice import InvoiceHandler
    from app.handlers.travel_expense import TravelExpenseHandler
    from app.handlers.voucher import VoucherHandler
    from app.handlers.dimension_voucher import DimensionVoucherHandler
    from app.handlers.agentic import AgenticHandler
    from app.handlers.credit_note import CreditNoteHandler
    from app.handlers.project_invoice import ProjectInvoiceHandler
    from app.handlers.project_lifecycle import ProjectLifecycleHandler
    from app.handlers.payment import PaymentHandler
    from app.handlers.reverse_payment import ReversePaymentHandler
    from app.handlers.payroll import PayrollHandler
    from app.handlers.supplier_invoice import SupplierInvoiceHandler
    from app.handlers.bank_reconciliation import BankReconciliationHandler
    from app.handlers.ledger_workflow import LedgerWorkflowHandler
    from app.handlers.receipt_expense import ReceiptExpenseHandler
    from app.handlers.reminder_fee import ReminderFeeHandler
    
    # Handlers Mapping
    handlers = {
        TaskType.CREATE_EMPLOYEE: EmployeeHandler,
        TaskType.UPDATE_EMPLOYEE: EmployeeHandler,
        TaskType.CREATE_CUSTOMER: CustomerHandler,
        TaskType.UPDATE_CUSTOMER: CustomerHandler,
        TaskType.CREATE_SUPPLIER: CustomerHandler,
        TaskType.CREATE_PRODUCT: ProductHandler,
        TaskType.CREATE_PROJECT: ProjectHandler,
        TaskType.CREATE_DEPARTMENT: DepartmentHandler,
        TaskType.CREATE_INVOICE: InvoiceHandler,
        TaskType.CREATE_TRAVEL_EXPENSE: TravelExpenseHandler,
        TaskType.DELETE_TRAVEL_EXPENSE: TravelExpenseHandler,
        TaskType.CREATE_VOUCHER: VoucherHandler,
        TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER: DimensionVoucherHandler,
        TaskType.REGISTER_PAYMENT: PaymentHandler,
        TaskType.REVERSE_PAYMENT: ReversePaymentHandler,
        TaskType.RUN_PAYROLL: PayrollHandler,
        TaskType.ISSUE_CREDIT_NOTE: CreditNoteHandler,
        TaskType.CREATE_PROJECT_INVOICE: ProjectInvoiceHandler,
        TaskType.PROJECT_LIFECYCLE: ProjectLifecycleHandler,
        TaskType.CREATE_SUPPLIER_INVOICE: SupplierInvoiceHandler,
        TaskType.RECONCILE_BANK_STATEMENT: BankReconciliationHandler,
        TaskType.ANALYZE_LEDGER_GROWTH: LedgerWorkflowHandler,
        TaskType.YEAR_END_CLOSE: LedgerWorkflowHandler,
        TaskType.MONTH_END_CLOSE: LedgerWorkflowHandler,
        TaskType.CORRECT_LEDGER_ERRORS: LedgerWorkflowHandler,
        TaskType.REGISTER_RECEIPT_EXPENSE: ReceiptExpenseHandler,
        TaskType.PROCESS_OVERDUE_INVOICE: ReminderFeeHandler,
        TaskType.UNKNOWN: AgenticHandler,
    }
    
    handler_class = handlers.get(task.task_type)
    
    if not handler_class:
        # Failsafe if we somehow get a task type that isn't connected
        handler_class = AgenticHandler
        
    entities_list = task.entities if isinstance(task.entities, list) else [task.entities]
    results = []
    
    for single_entity in entities_list:
        task_copy = task.model_copy()
        task_copy.entities = single_entity
        task_copy.raw_prompt = payload.prompt
        task_copy.files = payload.files
        
        handler_instance = handler_class(client, task_copy)
        res = handler_instance.execute()
        results.append(res)
    
    logger.info("task_executed", task_type=task.task_type, results=results)
    return {"status": "success", "results": results}
