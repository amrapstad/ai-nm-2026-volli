# Tripletex API Rulebook

This project now treats the Tripletex OpenAPI docs as the source of truth for endpoint selection.

Key global rules taken from the Tripletex docs:
- Authenticate with Basic Auth where username is `0` and password is the sandbox `sessionToken`.
- Prefer exact filters first: `id`, `organizationNumber`, `email`, or exact `number` before name contains-searches.
- Use `PUT` for updates and action endpoints.
- Endpoints with `/:action` are commands, not resources.
- Invoicing is not a single `POST /invoice` with arbitrary lines. The deterministic flow is `POST /order` -> `POST /order/orderline` -> `POST /invoice`.
- Customer payments are registered through `PUT /invoice/{id}/:payment`.
- Credit notes are created through `PUT /invoice/{id}/:createCreditNote`.
- For sales order lines, use outgoing VAT types, not incoming VAT types.
- The new docs site is ahead of the frozen local `swagger.json`; notably `ledger/accountingDimensionName` and `ledger/accountingDimensionValue` exist in the docs even though the old local swagger copy does not list them.

## Supported task rules

### Employee
- `create_employee`
  - Lookup: `GET /department`
  - Write: `POST /employee`
  - Rule: if the prompt does not provide a department, fetch one usable department and attach it.
- `update_employee`
  - Lookup: `GET /employee?email=...&fields=id,email,version`
  - Write: `PUT /employee/{id}`
  - Rule: carry returned `version` into the update payload.

### Customer and supplier
- `create_customer`
  - Lookup: `GET /customer?organizationNumber=...`, then `GET /customer?customerName=...`
  - Write: `POST /customer`
  - Rule: set `isCustomer=true`.
- `update_customer`
  - Lookup: `GET /customer`
  - Write: `PUT /customer/{id}`
- `create_supplier`
  - Lookup: `GET /supplier`
  - Write: `POST /supplier`
  - Rule: do not mix supplier creation into the customer resource.
- `create_supplier_invoice`
  - Lookup:
    - `GET /supplier?organizationNumber=...`
    - `GET /incomingInvoice/search?vendorId=...&invoiceNumber=...`
    - `GET /ledger/account?number=...&isApplicableForSupplierInvoice=true`
    - `GET /ledger/vatType?typeOfVat=INCOMING_INVOICE`
  - Write:
    - `POST /supplier` if the vendor does not exist
    - `POST /incomingInvoice?sendTo=ledger`
  - Rule: book supplier invoices through `incomingInvoice`, not customer invoice endpoints. Use the supplier-specific account filter and an incoming VAT type.
  - Rule: use `incomingInvoice/search` for duplicate protection when the sandbox allows it, but skip that lookup if the endpoint is forbidden and continue with the minimal booking flow.

### Product, department, project
- `create_product`
  - Write: `POST /product`
- `create_department`
  - Write: `POST /department`
- `create_project`
  - Lookup:
    - `GET /customer?organizationNumber=...` or `GET /customer?customerName=...`
    - `GET /employee?email=...` for project manager
  - Write: `POST /project`
  - Rule: if the linked customer does not exist, create a minimal customer first. If the prompt specifies a project manager, resolve the employee and include `projectManager.id` in the project payload.

### Direct invoice
- `create_invoice`
  - Lookup: `GET /customer`
  - Optional product lookup: `GET /product?productNumber=...`
  - Write sequence:
    - `POST /order`
    - `POST /order/orderline`
    - `POST /invoice?sendToCustomer=false`
  - Optional actions:
    - `PUT /invoice/{id}/:send`
    - `PUT /invoice/{id}/:payment`
  - Rule: line items determine the orderline shape. If a product id cannot be resolved, fall back to a text description line.
  - Rule: if the prompt says the invoice is already fully paid when created, prefer the documented `POST /invoice?paymentTypeId=...&paidAmount=...` prepayment parameters over a second payment call.
  - Rule: do not rely on `POST /invoice` default dispatch behavior. Explicitly pass `sendToCustomer=false`, then use `PUT /invoice/{id}/:send` only when the task actually asks for sending.
  - Rule: if invoice creation says the company is missing a bank account number, do not `PUT /company`. The OpenAPI exposes invoice bank settings on `ledger/account`, so update a bank account with `bankAccountNumber` and `isInvoiceAccount=true` instead.

### Project invoice
- `create_project_invoice`
  - Lookup:
    - `GET /customer`
    - `GET /project`
    - `GET /employee`
    - `GET /activity` for hours-based flows
  - Fixed-price milestone flow:
    - `PUT /project/{id}` with `isFixedPrice`, `fixedprice`, optional `projectManager`, and `version`
    - `POST /order`
    - `POST /order/orderline`
    - `POST /invoice?sendToCustomer=false`
  - Hours flow:
    - `POST /timesheet/entry`
    - `POST /order`
    - `POST /order/orderline`
    - `POST /invoice?sendToCustomer=false`
  - Rule: prompts mentioning fixed price or milestone billing belong here, not in the generic invoice handler.
  - Rule: create project invoices without dispatch first; sending is a separate action and avoids the missing-bank-account validation seen on `POST /invoice`.

### Full project lifecycle
- `project_lifecycle`
  - Lookup:
    - `GET /customer`
    - `GET /project`
    - `GET /employee`
    - `GET /activity`
    - `GET /supplier`
  - Write sequence:
    - `POST /customer` only if the customer does not exist
    - `POST /employee` only for missing project manager or consultants
    - `POST /project` or `PUT /project/{id}` to store the project and budget
    - `POST /activity`
    - `POST /project/projectActivity`
    - `POST /project/participant` only if timesheet registration rejects an employee
    - `POST /timesheet/entry` for each named employee
    - `POST /supplier` only if the supplier does not exist
    - `POST /project/orderline` to register the supplier cost on the project
    - `POST /order`
    - `POST /order/orderline`
    - `POST /invoice?sendToCustomer=false`
  - Rule: this is a dedicated Tier 3 workflow. Do not collapse it to `create_project`, `create_supplier`, or `create_invoice`.
  - Rule: use `project/orderline` for the external supplier cost instead of inventing a synthetic incoming invoice when the prompt only states a project cost amount.
  - Rule: non-chargeable `project/orderline` cost lines should carry `unitCostCurrency` only. Do not also send `unitPriceExcludingVatCurrency`, because Tripletex can reject that as “Ordrelinjen er ikke fakturerbar.”

### Payment and credit note
- `register_payment`
  - Lookup:
    - `GET /customer`
    - `GET /invoice?customerId=...&invoiceDateFrom=...&invoiceDateTo=...`
  - Write: `PUT /invoice/{id}/:payment`
  - Rule: pay the outstanding amount, not the original gross amount if the invoice is partially paid.
- `reverse_payment`
  - Lookup:
    - `GET /customer`
    - `GET /invoice?customerId=...&invoiceDateFrom=...&invoiceDateTo=...`
    - `GET /invoice/{id}?fields=id,voucher(id),postings(amount,date,voucher(id))`
  - Write: `PUT /ledger/voucher/{id}/:reverse`
  - Rule: reverse the negative payment voucher from the invoice postings, not the invoice voucher itself.
- `issue_credit_note`
  - Lookup:
    - `GET /customer`
    - `GET /invoice?...`
  - Write: `PUT /invoice/{id}/:createCreditNote`
  - Rule: match candidate invoices by customer first, then amount and/or line description.

### Custom accounting dimension voucher
- `create_custom_dimension_voucher`
  - Preferred lookups:
    - `GET /ledger/accountingDimensionName`
    - `GET /ledger/accountingDimensionValue/search`
  - Write sequence:
    - `POST /ledger/accountingDimensionName`
    - `POST /ledger/accountingDimensionValue`
    - `POST /ledger/voucher`
  - Rule: create the free dimension, create its values, then post a balanced voucher using `freeAccountingDimension1..3` on the posting, not the old `accountingDimensionValue1` field.

### Payroll
- `run_payroll`
  - Lookup:
    - `GET /employee?email=...`
    - `GET /salary/type`
  - Write: `POST /salary/transaction`
  - Fallback writes:
    - `PUT /employee/{id}` if the existing employee is missing `dateOfBirth`
    - `POST /employee/employment` if the employee has no active employment
  - Rule: resolve salary type ids dynamically from the current sandbox instead of hardcoding them. Existing employee records may still need repair before payroll can be posted.
  - Rule: simple employee creation can embed `employments` on `POST /employee`; only create a separate employment when later writes need an employment id.

### Travel expense
- `create_travel_expense`
  - Lookup:
    - `GET /employee`
    - `GET /travelExpense/paymentType` for expense lines
    - `GET /travelExpense/rateCategory` only if nested per diem creation is rejected
  - Preferred write sequence:
    - `POST /travelExpense` with embedded `travelDetails`, `perDiemCompensations`, and `costs`
  - Fallback write sequence:
    - `POST /travelExpense`
    - `POST /travelExpense/perDiemCompensation`
    - `POST /travelExpense/cost`
  - Rule: prefer one `POST /travelExpense` with nested lines to minimize API calls, but use `costs.amountCurrencyIncVat` plus `costs.paymentType`, not the older guessed amount fields. Avoid forcing `countryCode` on domestic per diem lines unless the sandbox explicitly supports it.
- `delete_travel_expense`
  - Lookup: `GET /travelExpense`
  - Write: `DELETE /travelExpense/{id}`

### Ledger workflows
- `analyze_ledger_growth`, `year_end_close`, `month_end_close`, `correct_ledger_errors`
  - Lookup: `GET /ledger/postingByDate`
  - Rule: call `ledger/postingByDate` with `dateFrom`, `dateTo`, paging, and optional `sorting`, but do not send `fields`. The endpoint summary explicitly says `fields` is unsupported even though the schema still lists it.
  - Rule: date corrective journals inside the affected accounting period, preferably on the last day of `monthTo`, instead of using the runtime clock.
  - Rule: on `POST /ledger/voucher`, send `amountGross` on each posting. The endpoint summary says only gross amounts are used on create, so plain `amount` is not sufficient for manual voucher posting.
- `process_overdue_invoice`
  - Lookup: `GET /invoice`
  - Rule: invoice reminder workflows must use `invoiceDueDate` for `fields`, sorting, and overdue checks. `dueDate` is not a valid top-level field on the `invoice` search endpoint.
  - Preferred write sequence:
    - `GET /ledger/account` for account `3400`
    - `POST /product` with zero VAT and `account.id = 3400`
    - `POST /order`
    - `POST /order/orderline`
    - `POST /invoice` with `sendToCustomer=false`
    - `PUT /invoice/{id}/:send`
    - `PUT /invoice/{id}/:payment`
  - Rule: when the prompt explicitly asks for debit `1500`, credit `3400`, and a separate reminder-fee invoice, create that fee invoice directly instead of relying only on `PUT /invoice/{id}/:createReminder`.
- `create_supplier_invoice` voucher fallback
  - Write: `POST /ledger/voucher`
  - Rule: if the sandbox forbids `incomingInvoice`, create explicit expense, VAT, and liability postings. Do not rely on auto-generated VAT rows from `amountGross`, because Tripletex can reject those rows as system-generated.

## Current code source of truth

The runtime mapping for these rules lives in:
- `app/planning/api_rules.py`

The router logs the selected rule before running the handler:
- `app/planning/router.py`

The invoice and project handlers now share the same outgoing VAT and payment constants:
- `app/handlers/invoice.py`
- `app/handlers/payment.py`
- `app/handlers/project_invoice.py`

The OpenAPI validator that checks the rulebook against `jsontxt.txt` lives in:
- `app/planning/openapi_catalog.py`
