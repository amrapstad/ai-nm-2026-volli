from dataclasses import dataclass

from app.planning.task_schema import TaskType


SALES_VAT_TYPE_BY_RATE = {
    0: 5,
    15: 31,
    25: 3,
}

INVOICE_PAYMENT_TYPE_ID = 1


@dataclass(frozen=True)
class ApiOperation:
    method: str
    endpoint: str
    purpose: str
    when: str = "always"


@dataclass(frozen=True)
class TaskApiRule:
    task_type: str
    summary: str
    required_entities: tuple[str, ...]
    selectors: tuple[str, ...]
    lookups: tuple[ApiOperation, ...]
    writes: tuple[ApiOperation, ...]
    notes: tuple[str, ...] = ()


TASK_API_RULES: dict[str, TaskApiRule] = {
    TaskType.CREATE_EMPLOYEE: TaskApiRule(
        task_type=TaskType.CREATE_EMPLOYEE,
        summary="Create employee with department fallback.",
        required_entities=("firstName", "lastName", "email"),
        selectors=("email",),
        lookups=(
            ApiOperation("GET", "department", "Find a usable department when the prompt did not provide one."),
        ),
        writes=(
            ApiOperation("POST", "employee", "Create the employee with userType and employment data."),
        ),
    ),
    TaskType.UPDATE_EMPLOYEE: TaskApiRule(
        task_type=TaskType.UPDATE_EMPLOYEE,
        summary="Find employee by email and update with optimistic locking.",
        required_entities=("email",),
        selectors=("email",),
        lookups=(
            ApiOperation("GET", "employee", "Resolve employee id and version for PUT."),
        ),
        writes=(
            ApiOperation("PUT", "employee/{id}", "Update employee using returned version."),
        ),
        notes=("Tripletex uses PUT plus version instead of PATCH for safe updates.",),
    ),
    TaskType.CREATE_CUSTOMER: TaskApiRule(
        task_type=TaskType.CREATE_CUSTOMER,
        summary="Create customer, preferring exact org-number match before name match.",
        required_entities=("name",),
        selectors=("organizationNumber", "name"),
        lookups=(
            ApiOperation("GET", "customer", "Check if the customer already exists."),
        ),
        writes=(
            ApiOperation("POST", "customer", "Create customer with isCustomer=true."),
        ),
    ),
    TaskType.UPDATE_CUSTOMER: TaskApiRule(
        task_type=TaskType.UPDATE_CUSTOMER,
        summary="Find customer first, then update by id.",
        required_entities=("name",),
        selectors=("organizationNumber", "name"),
        lookups=(
            ApiOperation("GET", "customer", "Resolve customer id before update."),
        ),
        writes=(
            ApiOperation("PUT", "customer/{id}", "Update customer fields."),
        ),
    ),
    TaskType.CREATE_SUPPLIER: TaskApiRule(
        task_type=TaskType.CREATE_SUPPLIER,
        summary="Create supplier in the supplier resource, not customer.",
        required_entities=("name",),
        selectors=("organizationNumber", "name"),
        lookups=(
            ApiOperation("GET", "supplier", "Check if supplier already exists."),
        ),
        writes=(
            ApiOperation("POST", "supplier", "Create supplier."),
        ),
    ),
    TaskType.CREATE_SUPPLIER_INVOICE: TaskApiRule(
        task_type=TaskType.CREATE_SUPPLIER_INVOICE,
        summary="Resolve or create supplier, try duplicate protection when allowed, resolve expense account and incoming VAT, then book supplier invoice with a ledger-voucher fallback if incomingInvoice is forbidden.",
        required_entities=("organizationNumber", "invoiceNumber", "amountInclVat", "accountNumber"),
        selectors=("organizationNumber", "invoiceNumber", "accountNumber", "vatRate"),
        lookups=(
            ApiOperation("GET", "supplier", "Resolve supplier by organization number or email."),
            ApiOperation("GET", "incomingInvoice/search", "Check whether the supplier invoice already exists for this vendor and invoice number."),
            ApiOperation("GET", "ledger/account", "Resolve supplier-invoice expense account by number."),
            ApiOperation("GET", "ledger/vatType", "Resolve incoming invoice VAT type for the requested rate."),
        ),
        writes=(
            ApiOperation("POST", "supplier", "Create supplier if it does not exist.", when="fallback"),
            ApiOperation("POST", "incomingInvoice", "Register supplier invoice directly to ledger using sendTo=ledger."),
            ApiOperation("POST", "ledger/voucher", "Fallback booking when the sandbox forbids incomingInvoice."),
        ),
        notes=(
            "If incomingInvoice/search is forbidden in the sandbox, skip duplicate protection and continue with the minimal booking flow.",
            "If POST incomingInvoice is forbidden in the sandbox, fall back to a balanced ledger voucher on expense, VAT, and accounts payable.",
        ),
    ),
    TaskType.CREATE_PRODUCT: TaskApiRule(
        task_type=TaskType.CREATE_PRODUCT,
        summary="Create product directly in product catalog, including sales VAT when stated.",
        required_entities=("name",),
        selectors=("number", "name", "vatRate"),
        lookups=(),
        writes=(
            ApiOperation("POST", "product", "Create product with price, cost, and optional vatType."),
        ),
    ),
    TaskType.CREATE_DEPARTMENT: TaskApiRule(
        task_type=TaskType.CREATE_DEPARTMENT,
        summary="Create department directly.",
        required_entities=("name",),
        selectors=("departmentNumber", "name"),
        lookups=(),
        writes=(
            ApiOperation("POST", "department", "Create department."),
        ),
    ),
    TaskType.CREATE_PROJECT: TaskApiRule(
        task_type=TaskType.CREATE_PROJECT,
        summary="Create project, linking customer and ensuring project manager exists first.",
        required_entities=("name",),
        selectors=("name", "organizationNumber", "customerName", "managerEmail"),
        lookups=(
            ApiOperation("GET", "customer", "Resolve linked customer by organization number or customerName.", when="when customer is present"),
            ApiOperation("GET", "employee", "Resolve project manager by email.", when="when managerEmail is present"),
            ApiOperation("GET", "department", "Find a default department when a missing project manager must be created.", when="fallback"),
        ),
        writes=(
            ApiOperation("POST", "customer", "Create a minimal customer if the requested linked customer does not exist.", when="fallback"),
            ApiOperation("POST", "employee", "Create a minimal project manager employee if the requested manager does not exist.", when="fallback"),
            ApiOperation("POST", "project", "Create project with linked customer."),
        ),
    ),
    TaskType.CREATE_INVOICE: TaskApiRule(
        task_type=TaskType.CREATE_INVOICE,
        summary="Always create invoice through order -> orderline -> invoice, with dispatch controlled separately.",
        required_entities=("organizationNumber",),
        selectors=("customerId", "organizationNumber", "customerName"),
        lookups=(
            ApiOperation("GET", "customer", "Resolve customer id."),
            ApiOperation("GET", "product", "Resolve product ids for explicit product lines.", when="when productNumber is present"),
            ApiOperation("GET", "invoice/paymentType", "Resolve a valid outgoing invoice payment type before registering prepaid payment.", when="when registerPaymentAfterCreate is true"),
            ApiOperation("GET", "invoice/{id}", "Reload outstanding totals before payment if create response lacks them.", when="when registering payment"),
        ),
        writes=(
            ApiOperation("POST", "order", "Create source order."),
            ApiOperation("POST", "order/orderline", "Create one order line per extracted line item."),
            ApiOperation("POST", "invoice", "Convert order to invoice with sendToCustomer=false unless the send action is intentionally called later."),
            ApiOperation("PUT", "invoice/{id}/:send", "Send invoice to customer or mark manual.", when="when sendToCustomer is requested"),
            ApiOperation("PUT", "invoice/{id}/:payment", "Register full payment on the created invoice.", when="when registerPaymentAfterCreate is true"),
        ),
        notes=(
            "Do not try to post invoice lines directly to /invoice.",
            "Use outgoing VAT type ids for sales order lines.",
            "Do not rely on POST /invoice default dispatch. Pass sendToCustomer=false and use PUT /invoice/{id}/:send only when the task explicitly asks for sending.",
        ),
    ),
    TaskType.REGISTER_PAYMENT: TaskApiRule(
        task_type=TaskType.REGISTER_PAYMENT,
        summary="Find outstanding customer invoice and register payment through invoice action endpoint.",
        required_entities=("organizationNumber",),
        selectors=("organizationNumber",),
        lookups=(
            ApiOperation("GET", "customer", "Resolve customer id."),
            ApiOperation("GET", "invoice", "List customer invoices with invoiceDateFrom and invoiceDateTo filters."),
            ApiOperation("GET", "invoice/paymentType", "Resolve a valid outgoing invoice payment type before registering payment."),
        ),
        writes=(
            ApiOperation("PUT", "invoice/{id}/:payment", "Register payment using paymentTypeId and paidAmount."),
        ),
    ),
    TaskType.REVERSE_PAYMENT: TaskApiRule(
        task_type=TaskType.REVERSE_PAYMENT,
        summary="Resolve invoice payment voucher from invoice postings, then reverse the payment voucher.",
        required_entities=("organizationNumber",),
        selectors=("organizationNumber", "description", "amount"),
        lookups=(
            ApiOperation("GET", "customer", "Resolve customer id."),
            ApiOperation("GET", "invoice", "List customer invoices and match by amount and line description."),
            ApiOperation("GET", "invoice/{id}", "Load invoice voucher and posting vouchers to identify the payment voucher."),
        ),
        writes=(
            ApiOperation("PUT", "ledger/voucher/{id}/:reverse", "Reverse the payment voucher so the invoice becomes outstanding again."),
        ),
    ),
    TaskType.ISSUE_CREDIT_NOTE: TaskApiRule(
        task_type=TaskType.ISSUE_CREDIT_NOTE,
        summary="Locate original invoice, then create credit note via invoice action endpoint.",
        required_entities=("organizationNumber",),
        selectors=("organizationNumber",),
        lookups=(
            ApiOperation("GET", "customer", "Resolve customer id."),
            ApiOperation("GET", "invoice", "List historical invoices for candidate matching."),
        ),
        writes=(
            ApiOperation("PUT", "invoice/{id}/:createCreditNote", "Create credit note from original invoice."),
        ),
    ),
    TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER: TaskApiRule(
        task_type=TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER,
        summary="Create custom accounting dimension, create values, then post balanced voucher.",
        required_entities=("dimensionName", "voucherAccount", "voucherAmount", "voucherDimensionValue"),
        selectors=("dimensionName", "voucherDimensionValue"),
        lookups=(
            ApiOperation("GET", "ledger/accountingDimensionName", "Search existing custom dimensions by name or active state.", when="preferred before create"),
            ApiOperation("GET", "ledger/accountingDimensionValue/search", "Search existing dimension values for the target dimension.", when="preferred before create"),
        ),
        writes=(
            ApiOperation("POST", "ledger/accountingDimensionName", "Create free accounting dimension."),
            ApiOperation("POST", "ledger/accountingDimensionValue", "Create requested dimension values."),
            ApiOperation("POST", "ledger/voucher", "Create voucher postings linked to accountingDimensionValue{dimensionIndex}."),
        ),
        notes=(
            "The docs site shows accountingDimensionName/accountingDimensionValue in OpenAPI 2.74 even though the frozen local swagger copy does not.",
            "AccountingDimensionValue creation uses dimensionIndex, not accountingDimensionName in the payload.",
        ),
    ),
    TaskType.RUN_PAYROLL: TaskApiRule(
        task_type=TaskType.RUN_PAYROLL,
        summary="Resolve employee, repair missing birth date if needed, ensure active employment, resolve salary types, then create salary transaction.",
        required_entities=("employeeEmail", "baseSalary", "bonusAmount"),
        selectors=("employeeEmail",),
        lookups=(
            ApiOperation("GET", "employee", "Resolve employee id by email."),
            ApiOperation("GET", "employee/employment", "Check whether the employee has an active employment in the payroll period."),
            ApiOperation("GET", "salary/type", "Find base salary and bonus salary types."),
        ),
        writes=(
            ApiOperation("POST", "employee", "Create a minimal employee if the payroll target does not exist.", when="fallback"),
            ApiOperation("PUT", "employee/{id}", "Populate required employee date of birth when missing.", when="fallback"),
            ApiOperation("POST", "employee/employment", "Create an active employment if the employee has none in the payroll period.", when="fallback"),
            ApiOperation("POST", "salary/transaction", "Create payroll transaction with payslip specifications."),
        ),
    ),
    TaskType.CREATE_PROJECT_INVOICE: TaskApiRule(
        task_type=TaskType.CREATE_PROJECT_INVOICE,
        summary="Resolve customer/project/employee, then run the fixed-price or hours invoice flow.",
        required_entities=("projectName", "organizationNumber"),
        selectors=("organizationNumber", "projectName", "managerEmail", "employeeEmail"),
        lookups=(
            ApiOperation("GET", "customer", "Resolve customer from organization number or name."),
            ApiOperation("GET", "project", "Resolve target project."),
            ApiOperation("GET", "employee", "Resolve project manager or employee when provided."),
            ApiOperation("GET", "activity", "Resolve activity for hours-based invoicing.", when="when hours flow is used"),
        ),
        writes=(
            ApiOperation("POST", "timesheet/entry", "Register hours on project.", when="when hours flow is used"),
            ApiOperation("POST", "order", "Create project order."),
            ApiOperation("POST", "order/orderline", "Create project invoice order line."),
            ApiOperation("POST", "invoice", "Invoice the order with sendToCustomer=false."),
        ),
        notes=(
            "Treat fixed-price milestone prompts as project invoicing, not generic invoice creation.",
            "Create the invoice first without dispatch and only send later if the prompt explicitly requires it.",
        ),
    ),
    TaskType.PROJECT_LIFECYCLE: TaskApiRule(
        task_type=TaskType.PROJECT_LIFECYCLE,
        summary="Create the project, register hours and supplier cost, then invoice the full project budget with the smallest viable project workflow.",
        required_entities=("projectName", "organizationNumber", "budgetAmount"),
        selectors=("projectName", "organizationNumber", "supplierOrganizationNumber", "managerEmail"),
        lookups=(
            ApiOperation("GET", "customer", "Resolve or reuse the customer linked to the project."),
            ApiOperation("GET", "project", "Reuse an existing project when the same name already exists."),
            ApiOperation("GET", "employee", "Resolve project manager and project workers by email."),
            ApiOperation("GET", "activity", "Reuse an existing project activity for hour registration."),
            ApiOperation("GET", "supplier", "Resolve supplier for the external project cost."),
        ),
        writes=(
            ApiOperation("POST", "customer", "Create a minimal customer when the requested one does not exist.", when="fallback"),
            ApiOperation("POST", "employee", "Create missing project manager or worker employees.", when="fallback"),
            ApiOperation("POST", "project", "Create the project and store the stated budget as fixed price."),
            ApiOperation("POST", "activity", "Create a project activity used for all registered hours.", when="fallback"),
            ApiOperation("POST", "project/projectActivity", "Link the activity to the project."),
            ApiOperation("POST", "project/participant", "Link employee to project only if timesheet registration rejects the employee.", when="fallback"),
            ApiOperation("POST", "timesheet/entry", "Register project hours for each named employee."),
            ApiOperation("POST", "supplier", "Create the supplier if it does not exist.", when="fallback"),
            ApiOperation("POST", "project/orderline", "Register the supplier cost on the project as a non-chargeable cost line."),
            ApiOperation("POST", "order", "Create the customer-facing project order."),
            ApiOperation("POST", "order/orderline", "Create the invoiceable project order line."),
            ApiOperation("POST", "invoice", "Create the project invoice for 100% of the stated budget with sendToCustomer=false."),
        ),
    ),
    TaskType.CREATE_TRAVEL_EXPENSE: TaskApiRule(
        task_type=TaskType.CREATE_TRAVEL_EXPENSE,
        summary="Create travel expense with embedded per diem and cost lines, then fall back to subresources only if nested lines are rejected.",
        required_entities=("title",),
        selectors=("employeeEmail", "employeeName", "title"),
        lookups=(
            ApiOperation("GET", "employee", "Resolve employee for travel expense.", when="when employeeName is present"),
            ApiOperation("GET", "travelExpense/paymentType", "Resolve a payment type for cost lines.", when="when costs are present"),
            ApiOperation("GET", "travelExpense/rateCategory", "Resolve a per diem rate category.", when="when per diem fallback is needed"),
        ),
        writes=(
            ApiOperation("POST", "travelExpense", "Create travel expense, preferably with embedded perDiemCompensations and costs."),
            ApiOperation("POST", "travelExpense/perDiemCompensation", "Create per diem line when nested line payload is rejected."),
            ApiOperation("POST", "travelExpense/cost", "Create cost lines when nested line payload is rejected."),
        ),
        notes=(
            "Prefer one POST /travelExpense with nested subresources to minimize API calls.",
        ),
    ),
    TaskType.DELETE_TRAVEL_EXPENSE: TaskApiRule(
        task_type=TaskType.DELETE_TRAVEL_EXPENSE,
        summary="Find travel expense by title, then delete.",
        required_entities=("title",),
        selectors=("title",),
        lookups=(
            ApiOperation("GET", "travelExpense", "Resolve travel expense id by title."),
        ),
        writes=(
            ApiOperation("DELETE", "travelExpense/{id}", "Delete travel expense."),
        ),
    ),
    TaskType.CREATE_VOUCHER: TaskApiRule(
        task_type=TaskType.CREATE_VOUCHER,
        summary="Create voucher directly in ledger/voucher.",
        required_entities=("date", "description"),
        selectors=("date", "description"),
        lookups=(),
        writes=(
            ApiOperation("POST", "ledger/voucher", "Create voucher with postings."),
        ),
    ),
    TaskType.RECONCILE_BANK_STATEMENT: TaskApiRule(
        task_type=TaskType.RECONCILE_BANK_STATEMENT,
        summary="Read attached bank statement and reconcile both customer and supplier invoice payments with the smallest viable lookup set.",
        required_entities=(),
        selectors=("invoiceNumber", "supplierName", "paymentDate"),
        lookups=(
            ApiOperation("GET", "invoice", "Resolve customer invoices by invoice number from the bank statement."),
            ApiOperation("GET", "supplier", "Resolve supplier by statement text when an outgoing payment is detected."),
            ApiOperation("GET", "supplierInvoice", "List supplier invoices for the resolved supplier."),
            ApiOperation("GET", "incomingInvoice/search", "Fallback lookup when supplierInvoice access is unavailable."),
            ApiOperation("GET", "invoice/paymentType", "Resolve a valid outgoing payment type for customer invoice payments."),
        ),
        writes=(
            ApiOperation("PUT", "invoice/{id}/:payment", "Register incoming customer payments, including partial payments."),
            ApiOperation("POST", "supplierInvoice/{invoiceId}/:addPayment", "Register outgoing supplier payments with partialPayment=true."),
            ApiOperation("POST", "incomingInvoice/{voucherId}/addPayment", "Fallback payment registration when only incomingInvoice references are available."),
        ),
    ),
    TaskType.ANALYZE_LEDGER_GROWTH: TaskApiRule(
        task_type=TaskType.ANALYZE_LEDGER_GROWTH,
        summary="Analyze ledger growth, then create three internal projects and activities for the steepest-growing expense accounts.",
        required_entities=("year", "monthFrom", "monthTo"),
        selectors=("year", "monthFrom", "monthTo"),
        lookups=(
            ApiOperation("GET", "ledger/postingByDate", "Read January and February ledger postings to measure account growth."),
            ApiOperation("GET", "employee", "Resolve or create a valid project manager for internal projects."),
            ApiOperation("GET", "project", "Avoid recreating an internal project if it already exists."),
            ApiOperation("GET", "activity", "Avoid recreating an activity if it already exists."),
        ),
        writes=(
            ApiOperation("POST", "employee", "Create a fallback internal project manager when none exists.", when="fallback"),
            ApiOperation("POST", "project", "Create internal projects for the top three growth accounts."),
            ApiOperation("POST", "activity", "Create project activities for those internal projects."),
            ApiOperation("POST", "project/projectActivity", "Link each activity to its project."),
        ),
    ),
    TaskType.YEAR_END_CLOSE: TaskApiRule(
        task_type=TaskType.YEAR_END_CLOSE,
        summary="Use ledger postings plus prompt parameters to post depreciation, prepaid-expense reversal, and year-end tax expense.",
        required_entities=("year", "assets", "taxRate"),
        selectors=("year",),
        lookups=(
            ApiOperation("GET", "ledger/postingByDate", "Read the fiscal year to derive prepaid counterpart accounts and taxable result."),
            ApiOperation("GET", "ledger/account", "Resolve voucher account payloads for year-end postings."),
        ),
        writes=(
            ApiOperation("POST", "ledger/voucher", "Create depreciation, prepaid-reversal, and tax vouchers."),
        ),
    ),
    TaskType.MONTH_END_CLOSE: TaskApiRule(
        task_type=TaskType.MONTH_END_CLOSE,
        summary="Use year-to-date postings to release prepaid costs, post monthly depreciation, and accrue salary expense.",
        required_entities=("year", "month", "regularizationAmount"),
        selectors=("year", "month"),
        lookups=(
            ApiOperation("GET", "ledger/postingByDate", "Read year-to-date ledger postings to infer prepaid counterpart and salary accrual basis."),
            ApiOperation("GET", "ledger/account", "Resolve voucher account payloads for month-end postings."),
        ),
        writes=(
            ApiOperation("POST", "ledger/voucher", "Create month-end regularization, depreciation, and salary accrual vouchers."),
        ),
    ),
    TaskType.CORRECT_LEDGER_ERRORS: TaskApiRule(
        task_type=TaskType.CORRECT_LEDGER_ERRORS,
        summary="Inspect ledger postings, reverse the duplicate voucher, and create the minimum corrective journals for the other stated errors.",
        required_entities=("year", "monthFrom", "monthTo"),
        selectors=("year", "monthFrom", "monthTo"),
        lookups=(
            ApiOperation("GET", "ledger/postingByDate", "Read postings in the affected period and group them by voucher."),
            ApiOperation("GET", "ledger/account", "Resolve account payloads for corrective vouchers."),
        ),
        writes=(
            ApiOperation("PUT", "ledger/voucher/{id}/:reverse", "Reverse the duplicate voucher."),
            ApiOperation("POST", "ledger/voucher", "Post corrective journals for wrong account, missing VAT, and wrong amount."),
        ),
    ),
    TaskType.REGISTER_RECEIPT_EXPENSE: TaskApiRule(
        task_type=TaskType.REGISTER_RECEIPT_EXPENSE,
        summary="Extract one expense line from the attached receipt, resolve department and expense account, then book a balanced voucher with VAT.",
        required_entities=("itemName", "departmentName", "amountInclVat"),
        selectors=("itemName", "departmentName", "receiptDate"),
        lookups=(
            ApiOperation("GET", "department", "Resolve the target department, creating it only if missing."),
            ApiOperation("GET", "ledger/account", "Resolve the expense account and VAT/bank accounts for the voucher."),
        ),
        writes=(
            ApiOperation("POST", "department", "Create the named department if it does not exist.", when="fallback"),
            ApiOperation("POST", "ledger/voucher", "Book the selected receipt line with VAT and bank offset."),
        ),
    ),
    TaskType.PROCESS_OVERDUE_INVOICE: TaskApiRule(
        task_type=TaskType.PROCESS_OVERDUE_INVOICE,
        summary="Locate the oldest overdue invoice, create and send a separate reminder-fee invoice posted to 3400, and register the requested partial payment.",
        required_entities=("reminderChargeAmount", "partialPaymentAmount"),
        selectors=("partialPaymentAmount",),
        lookups=(
            ApiOperation("GET", "invoice", "Locate overdue invoices and choose the oldest outstanding candidate."),
            ApiOperation("GET", "ledger/account", "Resolve account 3400 for the reminder-fee product."),
            ApiOperation("GET", "invoice/paymentType", "Resolve a payment type for the partial payment."),
        ),
        writes=(
            ApiOperation("POST", "product", "Create a zero-VAT reminder-fee product tied to account 3400."),
            ApiOperation("POST", "order", "Create a customer order for the reminder fee."),
            ApiOperation("POST", "order/orderline", "Add the reminder-fee line to the order."),
            ApiOperation("POST", "invoice", "Create the reminder-fee invoice with sendToCustomer=false."),
            ApiOperation("PUT", "invoice/{id}/:send", "Send the reminder-fee invoice to the customer."),
            ApiOperation("PUT", "invoice/{id}/:payment", "Register the requested partial payment on the overdue invoice."),
        ),
        notes=(
            "Invoice lookups must use invoiceDueDate for fields and sorting. dueDate is not a valid top-level invoice field on this endpoint.",
            "Use a zero-VAT product with income account 3400 so the reminder-fee invoice books debit 1500 / credit 3400.",
        ),
    ),
}


def get_task_api_rule(task_type: str) -> TaskApiRule | None:
    return TASK_API_RULES.get(task_type)
