import json
import re
import unicodedata
from typing import Any

from google import genai
from google.genai import types

from app.config import settings
from app.logging_utils import get_logger
from app.planning.task_schema import NormalizedTask, TaskType
from app.utils.money import normalize_amount

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an expert accounting AI that extracts structured task specifications from natural language prompts.
The target system is the Tripletex API (Norwegian accounting system).

Analyze the prompt (which may be in Norwegian, English, Spanish, Portuguese, German, or French) and return ONLY valid JSON.

Available task_types:
- create_employee      (opprette/ansatt/employee/mitarbeiter/empleado)
- update_employee      (oppdatere ansatt/update employee)
- create_customer      (opprette/kunde/customer/client/Kunde)
- update_customer      (oppdatere kunde/update customer)
- create_product       (opprette/produkt/product/Produkt)
- create_department    (opprette/avdeling/department/Abteilung)
- create_project       (opprette/prosjekt/project/Projekt/proyecto)
- create_invoice       (opprette/faktura/invoice/Rechnung/factura)
- create_travel_expense(reiseregning/travel expense)
- delete_travel_expense(slette reiseregning/delete travel expense)
- create_voucher       (bilag/voucher)
- create_custom_dimension_voucher (dimension comptable personnalisee, dimension, Kostsenter)
- reverse_payment      (reverse returned payment / annulez le paiement / reverta o pagamento)
- unknown

Extract all entities into the entities object with camelCase field names:
- Employee: firstName, lastName, email, phoneNumber, employeeNr, userType, dateOfBirth (YYYY-MM-DD), startDate (YYYY-MM-DD)
- Customer: name, organizationNumber, email, isCustomer (always true for customers)
- Product: name, number, priceExcludingVatCurrency, costExcludingVatCurrency
- Department: name, departmentNumber
- Project: name, customerName (name of linked customer), startDate (YYYY-MM-DD), endDate (YYYY-MM-DD)
- Invoice: customerName, date (YYYY-MM-DD), dueDate (YYYY-MM-DD), amount
- CustomDimensionVoucher: dimensionName (e.g. Kostsenter), dimensionValues (list of strings, e.g. ["Kundeservice", "Okonomi"]), voucherAccount (integer account number), voucherAmount (float), voucherDimensionValue (the specific value for the voucher)

Role keywords -> userType field (REQUIRED, always include):
- administrator/kontoadministrator/admin/Kontoadministrator -> userType: "EXTENDED"
- standard/normal/vanlig -> userType: "STANDARD"
- no access/ingen tilgang -> userType: "NO_ACCESS"
- If role is not mentioned -> default to userType: "STANDARD"

Return JSON in EXACTLY this format (no extra text, no markdown):
{
  "task_type": "create_employee",
  "language": "no",
  "entities": {
    "firstName": "Ola",
    "lastName": "Nordmann",
    "email": "ola@example.org",
    "userType": "EXTENDED"
  },
  "actions": ["create employee with extended access"],
  "constraints": {},
  "confidence": 0.97,
  "missing_fields": [],
  "raw_reasoning_summary": "User wants to create an employee named Ola Nordmann as account administrator."
}
"""

MONTH_MAP = {
    "jan": 1,
    "january": 1,
    "januar": 1,
    "ene": 1,
    "enero": 1,
    "fev": 2,
    "feb": 2,
    "february": 2,
    "februar": 2,
    "febrero": 2,
    "mars": 3,
    "mar": 3,
    "march": 3,
    "marzo": 3,
    "apr": 4,
    "april": 4,
    "abr": 4,
    "abril": 4,
    "mai": 5,
    "may": 5,
    "mayo": 5,
    "jun": 6,
    "june": 6,
    "junio": 6,
    "juni": 6,
    "jul": 7,
    "july": 7,
    "julio": 7,
    "juli": 7,
    "aug": 8,
    "august": 8,
    "ago": 8,
    "agosto": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "set": 9,
    "setembro": 9,
    "septiembre": 9,
    "oct": 10,
    "october": 10,
    "okt": 10,
    "oktober": 10,
    "out": 10,
    "outubro": 10,
    "nov": 11,
    "november": 11,
    "noviembre": 11,
    "dez": 12,
    "dec": 12,
    "december": 12,
    "des": 12,
    "desember": 12,
    "diciembre": 12,
}

VAT_RATE_TO_TYPE = {
    0: 5,
    15: 31,
    25: 3,
}


def _normalize_for_match(value: str) -> str:
    replacements = str.maketrans({
        "ø": "o",
        "Ø": "O",
        "å": "a",
        "Å": "A",
        "æ": "ae",
        "Æ": "AE",
    })
    value = value.translate(replacements)
    normalized = unicodedata.normalize("NFKD", value)
    normalized = normalized.encode("ascii", "ignore").decode("ascii")
    normalized = normalized.lower()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value).strip(" \t\r\n.,;:")


def _extract_email(prompt: str) -> str:
    match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", prompt)
    return match.group(0).rstrip(".") if match else ""


def _extract_org_number(prompt: str) -> str:
    match = re.search(r"\b\d{9}\b", prompt)
    return match.group(0) if match else ""


def _extract_org_numbers(prompt: str) -> list[str]:
    return re.findall(r"\b\d{9}\b", prompt)


def _extract_invoice_number(prompt: str) -> str:
    match = re.search(r"\b([A-Z]{2,}(?:-[A-Z0-9]+)+)\b", prompt)
    return match.group(1) if match else ""


def _extract_quoted_values(prompt: str) -> list[str]:
    values = re.findall(r'"([^"]+)"', prompt)
    values.extend(re.findall(r"'([^'\n]{2,})'", prompt))
    return [_clean_text(value) for value in values]


def _extract_first_amount(prompt: str) -> float | None:
    match = re.search(r"(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)\b", prompt, re.IGNORECASE)
    if not match:
        return None
    return normalize_amount(match.group(1))


def _extract_first_amount_for_currency(prompt: str, currency: str) -> float | None:
    match = re.search(rf"(\d[\d .]*(?:[.,]\d+)?)\s*{currency}\b", prompt, re.IGNORECASE)
    if not match:
        return None
    return normalize_amount(match.group(1))


def _extract_labeled_amount(prompt: str, labels: list[str], currency_pattern: str = r"(?:NOK|kr)") -> float | None:
    for label in labels:
        match = re.search(
            rf"{label}\s*:?\s*(\d[\d .]*(?:[.,]\d+)?)\s*{currency_pattern}\b",
            prompt,
            re.IGNORECASE,
        )
        if match:
            return normalize_amount(match.group(1))
    return None


def _extract_last_exchange_rate(prompt: str) -> float | None:
    matches = re.findall(r"(\d[\d .]*(?:[.,]\d+)?)\s*NOK\s*/\s*EUR", prompt, re.IGNORECASE)
    if not matches:
        return None
    return normalize_amount(matches[-1])


def _extract_account_number(prompt: str) -> int | None:
    match = re.search(r"\b(?:konto|compte|account|cuenta|conta)\s+(\d{4,})\b", prompt, re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1))


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        cleaned = _clean_text(value)
        if not cleaned:
            continue
        key = _normalize_for_match(cleaned)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
    return deduped


def _parse_human_date(value: str) -> str | None:
    cleaned = _clean_text(value)
    if not cleaned:
        return None

    iso_match = re.search(r"(\d{4})-(\d{2})-(\d{2})", cleaned)
    if iso_match:
        return iso_match.group(0)

    numeric_match = re.search(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", cleaned)
    if numeric_match:
        day, month, year = numeric_match.groups()
        return f"{year}-{int(month):02d}-{int(day):02d}"

    month_match = re.search(r"(\d{1,2})\.?\s+([A-Za-z]+)\s+(\d{4})", cleaned)
    if not month_match:
        return None

    day, month_name, year = month_match.groups()
    month_key = _normalize_for_match(month_name).rstrip(".")
    month = MONTH_MAP.get(month_key)
    if not month:
        return None

    return f"{year}-{month:02d}-{int(day):02d}"


def _extract_named_date(prompt: str, labels: list[str]) -> str | None:
    for label in labels:
        match = re.search(label + r"\s*:?\s*([0-9A-Za-z.\s]+?\d{4})", prompt, re.IGNORECASE)
        if match:
            parsed = _parse_human_date(match.group(1))
            if parsed:
                return parsed
    return None


def _extract_name_after(prompt: str, patterns: list[str]) -> str:
    for pattern in patterns:
        match = re.search(pattern, prompt, re.IGNORECASE)
        if match:
            return _clean_text(match.group(1))
    return ""


def _split_name(full_name: str) -> tuple[str, str]:
    parts = [part for part in _clean_text(full_name).split(" ") if part]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " ".join(parts[1:])


def _extract_party_name(prompt: str, party_words: list[str]) -> str:
    for party_word in party_words:
        match = re.search(
            rf"{party_word}\s+(.+?)\s*\((?:[^)]*org[^)]*|\s*org[^)]*)\)",
            prompt,
            re.IGNORECASE,
        )
        if match:
            return _clean_text(match.group(1))
    return ""


def _extract_project_manager(prompt: str) -> tuple[str, str]:
    patterns = [
        r"prosjektleiar(?: er)?\s+([^(]+?)\s*\(([^)]+@[^)]+)\)",
        r"prosjektleder(?: er)?\s+([^(]+?)\s*\(([^)]+@[^)]+)\)",
        r"project manager(?: is)?\s+([^(]+?)\s*\(([^)]+@[^)]+)\)",
        r"projektleiter(?: ist)?\s+([^(]+?)\s*\(([^)]+@[^)]+)\)",
        r"chefe de projeto(?: e)?\s+([^(]+?)\s*\(([^)]+@[^)]+)\)",
        r"director del proyecto(?: es)?\s+([^(]+?)\s*\(([^)]+@[^)]+)\)",
        r"chef de projet(?: est)?\s+([^(]+?)\s*\(([^)]+@[^)]+)\)",
    ]
    for pattern in patterns:
        match = re.search(pattern, prompt, re.IGNORECASE)
        if match:
            return _clean_text(match.group(1)), match.group(2).strip()
    return "", ""


def _extract_first_named_org(prompt: str) -> str:
    match = re.search(r"(?:^|\n)([^\n]+?)\s*\n(?:Org\.?\s*nr|Org nr|Org\.nr)", prompt, re.IGNORECASE)
    if match:
        return _clean_text(match.group(1))
    return ""


def _extract_department_name(prompt: str) -> str:
    return _extract_name_after(
        prompt,
        [
            r"avdeling\s*:\s*([^\n.,]+)",
            r"avdeling\s+([^\n.,]+)",
            r"department\s*:\s*([^\n.,]+)",
            r"department\s+([^\n.,]+)",
            r"departement\s*:\s*([^\n.,]+)",
            r"departement\s+([^\n.,]+)",
            r"departamento\s*:\s*([^\n.,]+)",
            r"departamento\s+([^\n.,]+)",
            r"abteilung\s*:\s*([^\n.,]+)",
            r"abteilung\s+([^\n.,]+)",
        ],
    )


def _extract_period_month_year(normalized_prompt: str) -> tuple[int, int] | None:
    unique_months = sorted(set(MONTH_MAP.items()), key=lambda item: len(item[0]), reverse=True)
    for month_token, month in unique_months:
        match = re.search(rf"\b(?:de\s+)?{re.escape(month_token)}(?:\s+de)?\s+(20\d{{2}})\b", normalized_prompt)
        if match:
            return int(match.group(1)), month
    return None


def _extract_receipt_line_amount(prompt: str, item_name: str) -> float | None:
    normalized_target = _normalize_for_match(item_name)
    for line in prompt.splitlines():
        if normalized_target and normalized_target in _normalize_for_match(line):
            match = re.search(r"(\d[\d .]*(?:[.,]\d+)?)\s*(?:kr|nok)\b", line, re.IGNORECASE)
            if match:
                return normalize_amount(match.group(1))
    return None


def _extract_receipt_date(prompt: str) -> str | None:
    match = re.search(r"KVITTERING\s*-\s*(\d{1,2}\.\d{1,2}\.\d{4})", prompt, re.IGNORECASE)
    if not match:
        return None
    return _parse_human_date(match.group(1))


def _detect_language(normalized_prompt: str) -> str:
    if any(token in normalized_prompt for token in ("mitarbeiter", "rechnung", "mwst", "reisekostenabrechnung", "kontoauszug", "hauptbuch")):
        return "de"
    if any(
        token in normalized_prompt
        for token in (
            "fornecedor",
            "fatura",
            "registe uma",
            "registe um",
            "migracao",
            "consultoria",
            "salario",
            "despesa de viagem",
            "funcionario",
            "extrato bancario",
            "carta de oferta",
        )
    ):
        return "pt"
    if any(
        token in normalized_prompt
        for token in (
            "precio fijo",
            "cliente",
            "facture al cliente",
            "numero de organizacion",
            "dimension contable",
            "gasto de viaje",
            "gastos de viaje",
            "nota de gastos",
            "revierta el pago",
            "importe pendiente",
            "libro mayor",
        )
    ):
        return "es"
    if any(
        token in normalized_prompt
        for token in (
            "prix forfaitaire",
            "facturez",
            "chef de projet",
            "dimension comptable",
            "comptabilisez",
            "fournisseur",
            "enregistrez",
            "projet",
            "employe",
            "facture",
            "note de frais",
            "grand livre",
            "cloture mensuelle",
            "cloture annuelle",
            "paie",
        )
    ):
        return "fr"
    if any(
        token in normalized_prompt
        for token in (
            "opprett",
            "utestaende",
            "leverand",
            "leverandorfaktura",
            "tilsett",
            "avdelingar",
            "fastpris",
            "kjor lonn",
            "koyr lon",
            "regnskapsdimensjon",
            "rekneskapsdimensjon",
            "reiseregning",
            "reiserekning",
            "arsoppgjor",
            "hovedboken",
            "forfalt faktura",
            "forfallen faktura",
            "purregebyr",
        )
    ):
        return "no"
    return "en"


def _build_task(task_type: str, prompt: str, entities: dict[str, Any], actions: list[str], summary: str) -> NormalizedTask:
    return NormalizedTask(
        task_type=task_type,
        language=_detect_language(_normalize_for_match(prompt)),
        entities=entities,
        actions=actions,
        constraints={},
        confidence=0.98,
        missing_fields=[],
        raw_reasoning_summary=summary,
    )


def _match_bank_reconciliation(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in (
            "bankutskrift",
            "bankutskrifta",
            "kontoauszug",
            "extrato bancario",
            "extracto bancario",
            "bank statement",
            "open invoices",
            "opne fakturaer",
            "faturas em aberto",
            "facturas abiertas",
            "offenen rechnungen",
        )
    ):
        return None

    return _build_task(
        TaskType.RECONCILE_BANK_STATEMENT,
        prompt,
        {},
        ["Read attached bank statement", "Match open customer invoices", "Match open supplier invoices"],
        "Prompt asks to reconcile an attached bank statement against open customer and supplier invoices.",
    )


def _match_project_lifecycle(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in (
            "prosjektsyklusen",
            "prosjektsyklusen",
            "project lifecycle",
            "projektzyklus",
            "ciclo de vida completo del proyecto",
            "cycle de vie complet du projet",
            "ciclo de vida completo do projeto",
        )
    ):
        return None

    project_name = _extract_quoted_values(prompt)[0] if _extract_quoted_values(prompt) else ""
    if not project_name:
        return None

    customer_match = re.search(
        r"""['"][^'"]+['"]\s*\(([^,()]+),\s*(?:[^)]*org[^)]*)\)""",
        prompt,
        re.IGNORECASE,
    )
    org_numbers = _extract_org_numbers(prompt)
    budget_match = re.search(
        r"(?:budsjett|budget(?:tet)?|presupuesto|orcamento)(?:\s+(?:de|of))?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)",
        prompt,
        re.IGNORECASE,
    )
    supplier_match = re.search(
        r"(?:leverand[oø]rkostnad|supplier cost|costo de proveedor|cout fournisseur|lieferantenkosten)\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+(?:fr[åa]|fra|from|de|von)\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
        prompt,
        re.IGNORECASE,
    )
    employee_matches = re.findall(
        r"([A-ZÆØÅÄÖÜÁÉÍÓÚÑÀÈÌÒÙÇ][^()0-9]+?)\s*\(([^,()]+),\s*([^()]+@[^()]+)\)\s*(\d+(?:[.,]\d+)?)\s*(?:hours|horas|heures|stunden|timer|timar)\b",
        prompt,
        re.IGNORECASE,
    )
    if not supplier_match:
        supplier_match = re.search(
            r"(?:supplier cost|costo de proveedor|cout fournisseur|lieferantenkosten|leverand[oø]rkostnad)(?:\s+(?:de|of))?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+(?:fr[åa]|fra|from|de|von)\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
            prompt,
            re.IGNORECASE,
        )
    if not supplier_match:
        supplier_match = re.search(
            r"(?:leverandorkostnad|supplier cost|costo de proveedor|cout fournisseur|lieferantenkosten)(?:\s+de)?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+(?:fra|from|de|von)\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if len(employee_matches) < 2 or not budget_match or not supplier_match:
        return None

    hours_entries = []
    manager_name = ""
    manager_email = ""
    for name, role, email, hours in employee_matches:
        cleaned_name = re.sub(
            r"^(?:registrer timer:\s*|registrer timar:\s*|registre horas:\s*|register hours:\s*|enregistrez le temps\s*:\s*|enregistrer le temps\s*:\s*|registrez le temps\s*:\s*|registre le temps\s*:\s*|og\s+|y\s+|and\s+|et\s+)",
            "",
            _clean_text(name),
            flags=re.IGNORECASE,
        )
        cleaned_role = _clean_text(role)
        cleaned_email = email.strip()
        hours_entries.append(
            {
                "employeeName": cleaned_name,
                "employeeEmail": cleaned_email,
                "role": cleaned_role,
                "hours": normalize_amount(hours),
            }
        )
        normalized_role = _normalize_for_match(cleaned_role)
        if not manager_email and any(
            token in normalized_role
            for token in ("prosjektleder", "prosjektleiar", "project manager", "director del proyecto", "chef de projet", "projektleiter")
        ):
            manager_name = cleaned_name
            manager_email = cleaned_email

    if not manager_email and hours_entries:
        manager_name = hours_entries[0]["employeeName"]
        manager_email = hours_entries[0]["employeeEmail"]

    return _build_task(
        TaskType.PROJECT_LIFECYCLE,
        prompt,
        {
            "projectName": project_name,
            "customerName": _clean_text(customer_match.group(1)) if customer_match else "",
            "organizationNumber": org_numbers[0] if org_numbers else "",
            "budgetAmount": normalize_amount(budget_match.group(1)),
            "managerName": manager_name,
            "managerEmail": manager_email,
            "hoursEntries": hours_entries,
            "supplierName": _clean_text(supplier_match.group(2)),
            "supplierOrganizationNumber": org_numbers[1] if len(org_numbers) > 1 else "",
            "supplierCostAmount": normalize_amount(supplier_match.group(1)),
        },
        ["Create project", "Register project hours", "Register supplier cost", "Invoice the customer project"],
        "Prompt asks to execute a complete project workflow with project creation, hour registration, supplier cost registration, and customer invoicing.",
    )


def _match_project_lifecycle_v2(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in (
            "prosjektsyklusen",
            "project lifecycle",
            "projektzyklus",
            "ciclo de vida completo del proyecto",
            "cycle de vie complet du projet",
            "ciclo de vida completo do projeto",
        )
    ):
        return None

    quoted_values = _extract_quoted_values(prompt)
    project_name = quoted_values[0] if quoted_values else ""
    if not project_name:
        return None

    customer_match = re.search(
        r"""['"][^'"]+['"]\s*\(([^,()]+),\s*(?:[^)]*org[^)]*)\)""",
        prompt,
        re.IGNORECASE,
    )
    org_numbers = _extract_org_numbers(prompt)
    budget_amount = (
        _extract_labeled_amount(normalized_prompt, [r"budsjett(?:et)?", r"budget(?:tet)?", r"presupuesto", r"orcamento"], currency_pattern=r"(?:nok|kr)")
        or _extract_labeled_amount(normalized_prompt, [r"budget(?:tet)?\s+von", r"budget(?:tet)?\s+of", r"orcamento\s+de"], currency_pattern=r"(?:nok|kr)")
    )

    supplier_match = re.search(
        r"(?:leverand[oø]rkostnad|supplier cost|costo de proveedor|co[uû]t fournisseur|lieferantenkosten|custo de fornecedor)(?:\s+(?:de|of|von|fra|from))?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)\s+(?:fra|from|de|von)\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
        prompt,
        re.IGNORECASE,
    )
    if not supplier_match:
        supplier_match = re.search(
            r"(?:leverandorkostnad|supplier cost|costo de proveedor|cout fournisseur|lieferantenkosten|custo de fornecedor)(?:\s+(?:de|of|von|fra|from))?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+(?:fra|from|de|von)\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
            normalized_prompt,
            re.IGNORECASE,
        )

    employee_matches = re.findall(
        r"([A-ZÃ†Ã˜Ã…Ã„Ã–ÃœÃÃ‰ÃÃ“ÃšÃ‘Ã€ÃˆÃŒÃ’Ã™Ã‡][^()0-9]+?)\s*\(([^,()]+),\s*([^()]+@[^()]+)\)\s*(\d+(?:[.,]\d+)?)\s*(?:hours|horas|heures|stunden|timer|timar)\b",
        prompt,
        re.IGNORECASE,
    )
    if len(employee_matches) < 2 or budget_amount is None or not supplier_match:
        return None

    hours_entries = []
    manager_name = ""
    manager_email = ""
    for name, role, email, hours in employee_matches:
        cleaned_name = re.sub(
            r"^(?:registrer timer:\s*|registrer timar:\s*|registre horas:\s*|registe horas:\s*|register hours:\s*|erfassen sie stunden:\s*|enregistrez le temps\s*:\s*|enregistrer le temps\s*:\s*|registrez le temps\s*:\s*|registre le temps\s*:\s*|og\s+|und\s+|y\s+|e\s+|and\s+|et\s+)",
            "",
            _clean_text(name),
            flags=re.IGNORECASE,
        )
        cleaned_role = _clean_text(role)
        cleaned_email = email.strip()
        hours_entries.append(
            {
                "employeeName": cleaned_name,
                "employeeEmail": cleaned_email,
                "role": cleaned_role,
                "hours": normalize_amount(hours),
            }
        )
        normalized_role = _normalize_for_match(cleaned_role)
        if not manager_email and any(
            token in normalized_role
            for token in ("prosjektleder", "prosjektleiar", "project manager", "director del proyecto", "chef de projet", "projektleiter", "gestor de projeto")
        ):
            manager_name = cleaned_name
            manager_email = cleaned_email

    if not manager_email and hours_entries:
        manager_name = hours_entries[0]["employeeName"]
        manager_email = hours_entries[0]["employeeEmail"]

    return _build_task(
        TaskType.PROJECT_LIFECYCLE,
        prompt,
        {
            "projectName": project_name,
            "customerName": _clean_text(customer_match.group(1)) if customer_match else "",
            "organizationNumber": org_numbers[0] if org_numbers else "",
            "budgetAmount": budget_amount,
            "managerName": manager_name,
            "managerEmail": manager_email,
            "hoursEntries": hours_entries,
            "supplierName": _clean_text(supplier_match.group(2)),
            "supplierOrganizationNumber": org_numbers[1] if len(org_numbers) > 1 else "",
            "supplierCostAmount": normalize_amount(supplier_match.group(1)),
        },
        ["Create project", "Register project hours", "Register supplier cost", "Invoice the customer project"],
        "Prompt asks to execute a complete project workflow with project creation, hour registration, supplier cost registration, and customer invoicing.",
    )


def _match_receipt_expense(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(token in normalized_prompt for token in ("receipt", "recibo", "kvittering", "quittung")):
        return None
    if not any(token in normalized_prompt for token in ("expense", "gasto", "despesa", "ausgabe", "utgift", "trenger")):
        return None

    item_name = _extract_name_after(
        prompt,
        [
            r"expense of\s+([^,.]+?)\s+(?:from|on)\s+this\s+receipt",
            r"need(?:s)?\s+the\s+([^,.]+?)\s+expense\s+from\s+this\s+receipt",
            r"gasto de\s+([^,.]+?)\s+de este\s+recibo",
            r"despesa de\s+([^,.]+?)\s+deste\s+recibo",
            r"die\s+([^,.]+?)-ausgabe\s+aus\s+dieser\s+quittung",
            r"trenger\s+([^,.]+?)\s+fra\s+denne\s+kvitteringen",
            r"utgifta?\s+til\s+([^,.]+?)\s+fr[åa]\s+denne\s+kvitteringa",
            r"utgiften\s+til\s+([^,.]+?)\s+fra\s+denne\s+kvitteringen",
        ],
    )
    if not item_name:
        return None

    department_name = _extract_department_name(prompt)
    if not department_name:
        return None

    amount_incl_vat = _extract_receipt_line_amount(prompt, item_name)
    if amount_incl_vat is None:
        return None

    vat_rate_match = re.search(r"(?:MVA|MwSt|IVA|TVA)\s*(\d+(?:[.,]\d+)?)\s*%", prompt, re.IGNORECASE)
    vat_rate = normalize_amount(vat_rate_match.group(1)) if vat_rate_match else 25.0
    vat_amount = round(amount_incl_vat * vat_rate / (100.0 + vat_rate), 2)

    return _build_task(
        TaskType.REGISTER_RECEIPT_EXPENSE,
        prompt,
        {
            "itemName": item_name,
            "departmentName": department_name,
            "amountInclVat": amount_incl_vat,
            "vatRate": vat_rate,
            "vatAmount": vat_amount,
            "receiptDate": _extract_receipt_date(prompt),
            "vendorName": _extract_first_named_org(prompt),
            "organizationNumber": _extract_org_number(prompt),
        },
        ["Book receipt expense with department and VAT"],
        "Prompt asks to register one named expense line from an attached receipt with the correct department and VAT treatment.",
    )


def _match_fx_payment(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if "eur" not in normalized_prompt:
        return None
    if not any(
        token in normalized_prompt
        for token in ("exchange rate", "taxa de cambio", "valutadifferansen", "agio", "disagio")
    ):
        return None

    invoice_currency_amount = _extract_first_amount_for_currency(prompt, "EUR")
    payment_rate = _extract_last_exchange_rate(prompt)
    if invoice_currency_amount is None or payment_rate is None:
        return None

    customer_name = _extract_name_after(
        prompt,
        [
            r"to\s+(.+?)\s*\((?:org[^)]*)\)",
            r"ao\s+(.+?)\s*\((?:org[^)]*)\)",
            r"til\s+(.+?)\s*\((?:org[^)]*)\)",
        ],
    )

    return _build_task(
        TaskType.REGISTER_PAYMENT,
        prompt,
        {
            "customerName": customer_name,
            "organizationNumber": _extract_org_number(prompt),
            "invoiceCurrencyAmount": invoice_currency_amount,
            "paidAmountCurrency": invoice_currency_amount,
            "paymentRate": payment_rate,
            "paymentAmount": round(invoice_currency_amount * payment_rate, 2),
        },
        ["Register foreign-currency payment", "Let Tripletex post exchange-rate difference"],
        "Prompt asks to register payment for a EUR invoice using the current NOK/EUR rate.",
    )


def _match_year_end_close(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in ("arsoppgjor", "arsoppgjer", "year-end close", "year end close", "year-end closing", "year end closing", "encerramento anual", "jahresabschluss", "cierre anual", "cloture annuelle")
    ):
        return None

    asset_pattern = re.compile(
        r"([A-Za-zÆØÅæøå \-]+)\s*\((\d[\d .]*(?:[.,]\d+)?)\s*(?:kr|nok),\s*(\d+)\s*[a-zæøå]+[^,]*,\s*konto\s+(\d{4,})\)",
        re.IGNORECASE,
    )
    assets = []
    for name, cost, years, account_number in asset_pattern.findall(prompt):
        assets.append(
            {
                "name": _clean_text(name),
                "cost": normalize_amount(cost),
                "years": int(years),
                "assetAccount": int(account_number),
            }
        )
    if not assets:
        english_asset_pattern = re.compile(
            r"([A-Za-zA-Z0-9Ã†Ã˜Ã…Ã¦Ã¸Ã¥ \-]+)\s*\((\d[\d .]*(?:[.,]\d+)?)\s*(?:kr|nok),\s*(\d+)\s*(?:years?|jahre?)\b[^)]*?(?:konto|account|compte|cuenta)\s+(\d{4,})\)",
            re.IGNORECASE,
        )
        for name, cost, years, account_number in english_asset_pattern.findall(prompt):
            assets.append(
                {
                    "name": _clean_text(name),
                    "cost": normalize_amount(cost),
                    "years": int(years),
                    "assetAccount": int(account_number),
                }
            )
    if not assets:
        french_asset_pattern = re.compile(
            r"([A-Za-zA-Z0-9Ã†Ã˜Ã…Ã¦Ã¸Ã¥ \-]+)\s*\((\d[\d .]*(?:[.,]\d+)?)\s*(?:kr|nok),\s*(\d+)\s*ans?[^)]*?(?:compte|konto|account)\s+(\d{4,})\)",
            re.IGNORECASE,
        )
        for name, cost, years, account_number in french_asset_pattern.findall(prompt):
            assets.append(
                {
                    "name": _clean_text(name),
                    "cost": normalize_amount(cost),
                    "years": int(years),
                    "assetAccount": int(account_number),
                }
            )
    if not assets:
        portuguese_asset_pattern = re.compile(
            r"([-A-Za-zA-Z0-9Ã†Ã˜Ã…Ã¦Ã¸Ã¥_ ]+)\s*\((\d[\d .]*(?:[.,]\d+)?)\s*(?:kr|nok),\s*(\d+)\s*anos?[^)]*?(?:conta|konto|account)\s+(\d{4,})\)",
            re.IGNORECASE,
        )
        for name, cost, years, account_number in portuguese_asset_pattern.findall(prompt):
            assets.append(
                {
                    "name": _clean_text(name),
                    "cost": normalize_amount(cost),
                    "years": int(years),
                    "assetAccount": int(account_number),
                }
            )
    if not assets:
        normalized_asset_pattern = re.compile(
            r"([a-z0-9 \-]+)\s*\((\d[\d .]*(?:[.,]\d+)?)\s*(?:kr|nok),\s*(\d+)\s*(?:ar|years?|anos?|jahre?)\b[^)]*?(?:konto|account|compte|conta|cuenta)\s+(\d{4,})\)",
            re.IGNORECASE,
        )
        for name, cost, years, account_number in normalized_asset_pattern.findall(normalized_prompt):
            assets.append(
                {
                    "name": _clean_text(name).title(),
                    "cost": normalize_amount(cost),
                    "years": int(years),
                    "assetAccount": int(account_number),
                }
            )
    if not assets:
        french_normalized_asset_pattern = re.compile(
            r"([a-z0-9 \-]+)\s*\((\d[\d .]*(?:[.,]\d+)?)\s*(?:kr|nok),\s*(\d+)\s*ans?[^)]*?(?:compte|konto|account|conta|cuenta)\s+(\d{4,})\)",
            re.IGNORECASE,
        )
        for name, cost, years, account_number in french_normalized_asset_pattern.findall(normalized_prompt):
            assets.append(
                {
                    "name": _clean_text(name).title(),
                    "cost": normalize_amount(cost),
                    "years": int(years),
                    "assetAccount": int(account_number),
                }
            )
    if not assets:
        return None

    depreciation_accounts_match = re.search(
        r"(?:konto|account|compte|conta|cuenta)\s+(\d{4,})\s+(?:for|til|pour|para)\s+(?:avskrivningskostnad|depreciation expense|amortissement|despesa de depreciacao|abschreibungsaufwand|gasto de depreciacion).+?(?:og|and|et|e|y)\s+(\d{4,})",
        normalized_prompt,
        re.IGNORECASE,
    )
    tax_accounts_match = re.search(r"(?:konto|account|compte|conta|cuenta)\s+(\d{4,})\s*/\s*(\d{4,})", normalized_prompt, re.IGNORECASE)

    return _build_task(
        TaskType.YEAR_END_CLOSE,
        prompt,
        {
            "year": int(re.search(r"\b(20\d{2})\b", prompt).group(1)),
            "assets": assets,
            "depreciationExpenseAccount": int(depreciation_accounts_match.group(1)) if depreciation_accounts_match else 6010,
            "accumulatedDepreciationAccount": int(depreciation_accounts_match.group(2)) if depreciation_accounts_match else 1209,
            "prepaidAccount": 1700,
            "prepaidAmount": _extract_labeled_amount(prompt, [r"totalt", r"total", r"insgesamt"], currency_pattern=r"(?:kr|nok)"),
            "taxRate": 22.0,
            "taxExpenseAccount": int(tax_accounts_match.group(1)) if tax_accounts_match else 8700,
            "taxLiabilityAccount": int(tax_accounts_match.group(2)) if tax_accounts_match else 2920,
        },
        ["Post annual depreciation vouchers", "Reverse prepaid expenses", "Post tax expense"],
        "Prompt asks to complete a simplified year-end close with depreciation, prepaid expense reversal, and tax expense.",
    )


def _match_month_end_close(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in ("cloture mensuelle", "month-end close", "month end close", "month-end closing", "month end closing", "manedsavslutning", "cierre mensual")
    ):
        return None

    period = _extract_period_month_year(normalized_prompt)
    if not period:
        return None

    regularization_amount = _extract_first_amount(prompt)
    if regularization_amount is None:
        return None

    prepaid_account_match = re.search(r"(?:compte|account|konto|cuenta|conta)\s+(\d{4,})", normalized_prompt)
    salary_provision_match = re.search(
        r"(?:debit|debiter|debit compte|debito cuenta|debito)\D+(\d{4,}).+?(?:credit|crediter|credit compte|credito cuenta|credito)\D+(\d{4,})",
        normalized_prompt,
    )
    if not salary_provision_match:
        salary_provision_match = re.search(r"(?:debit|debito)[^0-9]*(\d{4,})[^0-9]+(?:credit|credito)[^0-9]*(\d{4,})", normalized_prompt)
    depreciation_cost_match = re.search(r"80050|co\S*t d'acquisition de\s+(\d[\d .]*(?:[.,]\d+)?)|acquisition cost\s+(\d[\d .]*(?:[.,]\d+)?)|costo de adquisicion\s+(\d[\d .]*(?:[.,]\d+)?)", prompt, re.IGNORECASE)
    if not depreciation_cost_match:
        depreciation_cost_match = re.search(r"costo de adquisicion\s+(\d[\d .]*(?:[.,]\d+)?)", normalized_prompt, re.IGNORECASE)
    useful_life_match = re.search(r"(?:duree de vie utile de|dur[ée]e de vie utile de)\s+(\d+)\s+ans", normalized_prompt)
    useful_life_match = useful_life_match or re.search(r"useful life\s+(\d+)\s+years?", normalized_prompt)
    useful_life_match = useful_life_match or re.search(r"vida util\s+(\d+)\s+anos?", normalized_prompt)
    depreciation_account_match = re.search(
        r"(?:amortissement|depreciation|avskrivning|depreciacion)[^)]*?(?:compte|account|konto|cuenta|conta)\s+(\d{4,})",
        normalized_prompt,
        re.IGNORECASE,
    )
    year, month = period

    return _build_task(
        TaskType.MONTH_END_CLOSE,
        prompt,
        {
            "year": year,
            "month": month,
            "regularizationAmount": regularization_amount,
            "prepaidAccount": int(prepaid_account_match.group(1)) if prepaid_account_match else 1720,
            "depreciationCost": normalize_amount(next(group for group in depreciation_cost_match.groups() if group) if depreciation_cost_match and depreciation_cost_match.groups() else depreciation_cost_match.group(0)) if depreciation_cost_match else 0.0,
            "depreciationYears": int(useful_life_match.group(1)) if useful_life_match else 1,
            "depreciationExpenseAccount": int(depreciation_account_match.group(1)) if depreciation_account_match else 6010,
            "accumulatedDepreciationAccount": 1209,
            "salaryExpenseAccount": int(salary_provision_match.group(1)) if salary_provision_match else 5000,
            "salaryPayableAccount": int(salary_provision_match.group(2)) if salary_provision_match else 2900,
        },
        ["Post monthly regularization", "Post monthly depreciation", "Post salary accrual if derivable"],
        "Prompt asks to complete a month-end close with prepaid-expense release, monthly depreciation, and salary accrual.",
    )


def _match_ledger_growth_analysis(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in ("hauptbuch", "hovedboken", "hovudboka", "greatest increase", "storst okning", "storst auke", "mayor incremento", "maior aumento", "grand livre", "plus forte hausse", "plus forte augmentation")
    ):
        return None
    if not any(
        token in normalized_prompt
        for token in ("internes projekt", "internt prosjekt", "intern prosjekt", "proyecto interno", "projeto interno", "projet interne")
    ):
        return None

    return _build_task(
        TaskType.ANALYZE_LEDGER_GROWTH,
        prompt,
        {"year": 2026, "monthFrom": 1, "monthTo": 2},
        ["Analyze expense growth", "Create internal projects", "Create project activities"],
        "Prompt asks to find the expense accounts with the strongest growth and create projects plus activities from them.",
    )


def _match_ledger_error_correction(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in ("grand livre", "libro mayor", "livro razao", "hauptbuch", "hovedboken", "hovudboka", "4 erreurs", "4 errores", "4 erros", "4 fehler", "4 feila", "4 feil", "4 feilene")
    ):
        return None

    wrong_account_clause = re.search(
        r"(?:wrong account|mauvais compte|cuenta incorrecta|conta errada|falsche konto|feil konto)[^(]*\(([^)]*)\)",
        normalized_prompt,
        re.IGNORECASE,
    )
    duplicate_clause = re.search(
        r"(?:duplicate voucher|piece en double|comprobante duplicado|voucher duplicado|doppelter beleg|duplikat bilag|duplisert bilag)[^(]*\(([^)]*)\)",
        normalized_prompt,
        re.IGNORECASE,
    )
    missing_vat_clause = re.search(
        r"(?:missing vat line|ligne de tva manquante|linea de iva faltante|linha de iva em falta|fehlende mwst-?zeile|manglande mva-linje)[^(]*\(([^)]*)\)",
        normalized_prompt,
        re.IGNORECASE,
    )
    wrong_amount_clause = re.search(
        r"(?:incorrect amount|montant incorrect|importe incorrecto|valor incorreto|falscher betrag|feil belop)[^(]*\(([^)]*)\)",
        normalized_prompt,
        re.IGNORECASE,
    )

    wrong_account_match = re.search(
        r"(?:compte|cuenta|account|conta|konto)\s+(\d{4,}).+?(?:au lieu de|en lugar de|instead of|em vez de|statt)\s+(\d{4,}).+?(?:montant|importe|amount|valor|betrag)\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)",
        wrong_account_clause.group(1) if wrong_account_clause else "",
        re.IGNORECASE,
    )
    duplicate_match = re.search(
        r"(?:compte|cuenta|account|conta|konto)\s+(\d{4,}).+?(?:montant|importe|amount|valor|betrag)\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)",
        duplicate_clause.group(1) if duplicate_clause else "",
        re.IGNORECASE,
    )
    missing_vat_match = re.search(
        r"(?:compte|cuenta|account|conta|konto)\s+(\d{4,}).+?(?:montant ht|importe sin iva|amount excluding vat|valor sem iva|betrag ohne mwst)\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr).+?(?:compte|cuenta|account|conta|konto)\s+(\d{4,})",
        missing_vat_clause.group(1) if missing_vat_clause else "",
        re.IGNORECASE,
    )
    wrong_amount_match = re.search(
        r"(?:compte|cuenta|account|conta|konto)\s+(\d{4,}),?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr).+?(?:au lieu de|en lugar de|instead of|registado em vez de|em vez de|statt)\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)",
        wrong_amount_clause.group(1) if wrong_amount_clause else "",
        re.IGNORECASE,
    )

    if not wrong_account_match:
        wrong_account_match = re.search(
            r"falsche[s]?\s+konto[^(]*\(\s*konto\s+(\d{4,})\s+statt\s+(\d{4,}),\s*betrag\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not duplicate_match:
        duplicate_match = re.search(
            r"doppelter\s+beleg[^(]*\(\s*konto\s+(\d{4,}),\s*betrag\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not missing_vat_match:
        missing_vat_match = re.search(
            r"fehlende\s+mwst\.?-?zeile[^(]*\(\s*konto\s+(\d{4,}),\s*betrag\s+ohne\s+mwst\.?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr),\s*fehlende\s+mwst\.?\s+auf\s+konto\s+(\d{4,})\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not wrong_amount_match:
        wrong_amount_match = re.search(
            r"falscher\s+betrag[^(]*\(\s*konto\s+(\d{4,}),\s*(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+gebucht\s+statt\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not wrong_account_match:
        wrong_account_match = re.search(
            r"feil\s+konto[^(]*\(\s*konto\s+(\d{4,})\s+brukt\s+i\s+stedet\s+for\s+(\d{4,}),\s*belop\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not duplicate_match:
        duplicate_match = re.search(
            r"duplisert\s+bilag[^(]*\(\s*konto\s+(\d{4,}),\s*belop\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not missing_vat_match:
        missing_vat_match = re.search(
            r"manglende\s+mva-linje[^(]*\(\s*konto\s+(\d{4,}),\s*belop\s+ekskl\.?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+mangler\s+mva\s+pa\s+konto\s+(\d{4,})\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not wrong_amount_match:
        wrong_amount_match = re.search(
            r"feil\s+belop[^(]*\(\s*konto\s+(\d{4,}),\s*(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+bokfort\s+i\s+stedet\s+for\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not wrong_account_match:
        wrong_account_match = re.search(
            r"feil\s+konto[^(]*\(\s*konto\s+(\d{4,})\s+brukt\s+i\s+staden\s+for\s+(\d{4,}),\s*belop\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not duplicate_match:
        duplicate_match = re.search(
            r"duplikat\s+bilag[^(]*\(\s*konto\s+(\d{4,}),\s*belop\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not missing_vat_match:
        missing_vat_match = re.search(
            r"manglande\s+mva-linje[^(]*\(\s*konto\s+(\d{4,}),\s*belop\s+ekskl\.?\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+manglar\s+mva\s+pa\s+konto\s+(\d{4,})\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )
    if not wrong_amount_match:
        wrong_amount_match = re.search(
            r"feil\s+belop[^(]*\(\s*konto\s+(\d{4,}),\s*(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s+bokfort\s+i\s+staden\s+for\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:nok|kr)\s*\)",
            normalized_prompt,
            re.IGNORECASE,
        )

    if not all((wrong_account_match, duplicate_match, missing_vat_match, wrong_amount_match)):
        return None

    return _build_task(
        TaskType.CORRECT_LEDGER_ERRORS,
        prompt,
        {
            "year": 2026,
            "monthFrom": 1,
            "monthTo": 2,
            "wrongAccountCorrection": {
                "wrongAccount": int(wrong_account_match.group(1)),
                "correctAccount": int(wrong_account_match.group(2)),
                "amount": normalize_amount(wrong_account_match.group(3)),
            },
            "duplicateVoucher": {
                "account": int(duplicate_match.group(1)),
                "amount": normalize_amount(duplicate_match.group(2)),
            },
            "missingVatCorrection": {
                "account": int(missing_vat_match.group(1)),
                "baseAmount": normalize_amount(missing_vat_match.group(2)),
                "vatAccount": int(missing_vat_match.group(3)),
                "vatRate": 25.0,
            },
            "wrongAmountCorrection": {
                "account": int(wrong_amount_match.group(1)),
                "wrongAmount": normalize_amount(wrong_amount_match.group(2)),
                "correctAmount": normalize_amount(wrong_amount_match.group(3)),
            },
        },
        ["Find affected vouchers", "Reverse duplicate voucher", "Post corrective journal entries"],
        "Prompt asks to find explicit general-ledger errors and correct them with reversing or corrective entries.",
    )


def _match_reminder_workflow(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in (
            "overdue invoice",
            "factura vencida",
            "fatura vencida",
            "facture echue",
            "facture en retard",
            "uberfallige rechnung",
            "forfalt faktura",
            "forfalte faktura",
            "forfallen faktura",
            "forfalne faktura",
        )
    ):
        return None
    if not any(
        token in normalized_prompt
        for token in ("reminder", "recordatorio", "lembrete", "rappel", "mahngebuhr", "purregebyr")
    ):
        return None

    amounts = re.findall(r"(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)\b", prompt, re.IGNORECASE)
    if len(amounts) < 2:
        return None

    return _build_task(
        TaskType.PROCESS_OVERDUE_INVOICE,
        prompt,
        {
            "reminderChargeAmount": normalize_amount(amounts[0]),
            "partialPaymentAmount": normalize_amount(amounts[-1]),
        },
        ["Create reminder with charge", "Register partial payment on overdue invoice"],
        "Prompt asks to process an overdue customer invoice with a reminder charge and a partial payment.",
    )


def _match_supplier(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if any(
        token in normalized_prompt
        for token in (
            "project lifecycle",
            "prosjektsyklusen",
            "cycle de vie complet du projet",
            "ciclo de vida completo del proyecto",
            "ciclo de vida completo do projeto",
            "projektzyklus",
        )
    ):
        return None
    if not re.search(r"\b(?:regist\w*|enregistr\w*|create|opprett|lag|crie|creez|cree)\b.*\b(?:fornecedor|supplier|leverand\w+|fournisseur)\b", normalized_prompt):
        return None

    name = _extract_name_after(
        prompt,
        [
            r"fornecedor\s+(.+?)\s+(?:com|with)\s+(?:numero|number|n[ºo])",
            r"supplier\s+(.+?)\s+(?:with)\s+(?:organization|number)",
            r"leverand[oø]r(?:en)?\s+(.+?)\s+(?:med)\s+(?:org|organisasjonsnummer)",
        ],
    )

    if not name and "fournisseur" in normalized_prompt:
        name = _extract_name_after(
            prompt,
            [r"fournisseur\s+(.+?)\s+avec\s+le\s+num\S*ro\s+d['’]organisation"],
        )
    if not name:
        name = _extract_name_after(
            prompt,
            [
                r"fornecedor\s+(.+?)\s+com\s+(?:n\S*mero|numero)\s+de\s+organiza\S+",
                r"supplier\s+(.+?)\s+with\s+organization",
                r"leverand\S+\s+(.+?)\s+med\s+organisasjonsnummer",
                r"fournisseur\s+(.+?)\s+avec\s+le\s+num\S*ro\s+d\S*organisation",
                r"(?:fornecedor|supplier|leverand\S+|fournisseur)\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
                r"(?:fornecedor|supplier|leverand\S+|fournisseur)\s+(.+?)\s+e-?mail",
            ],
        )

    return _build_task(
        TaskType.CREATE_SUPPLIER,
        prompt,
        {
            "name": name,
            "organizationNumber": _extract_org_number(prompt),
            "email": _extract_email(prompt),
        },
        ["Create supplier"],
        "Prompt explicitly asks to register a supplier.",
    )


def _match_supplier_invoice(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    invoice_tokens = (
        "leverandorfaktura",
        "supplier invoice",
        "factura del proveedor",
        "fatura do fornecedor",
        "facture fournisseur",
    )
    if not any(token in normalized_prompt for token in invoice_tokens):
        return None

    supplier_name = _extract_name_after(
        prompt,
        [
            r"fra\s+leverand\S*\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
            r"from\s+supplier\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
            r"do\s+fornecedor\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
            r"del\s+proveedor\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
            r"du\s+fournisseur\s+(.+?)\s*\((?:[^)]*org[^)]*)\)",
        ],
    ) or _extract_party_name(prompt, ["supplier", "fornecedor", "proveedor", "fournisseur"])
    if not supplier_name:
        supplier_name = _extract_first_named_org(prompt)
    description = _extract_name_after(
        prompt,
        [
            r"gjelder\s+([^,.]+)",
            r"concerns\s+([^,.]+)",
            r"corresponde a\s+([^,.]+)",
            r"refere-se a\s+([^,.]+)",
            r"concerne\s+([^,.]+)",
        ],
    )
    if not description:
        description_match = re.search(r"Beskrivelse\s+Belop\s*\n([^\n]+?)\s+\d[\d .]*(?:[.,]\d+)?\s*(?:kr|nok)", prompt, re.IGNORECASE)
        if description_match:
            description = _clean_text(description_match.group(1))

    account_number = _extract_account_number(prompt)
    if account_number is None:
        account_match = re.search(r"Konto\s*:\s*(\d{4,})", prompt, re.IGNORECASE)
        if account_match:
            account_number = int(account_match.group(1))

    amount_incl_vat = _extract_labeled_amount(prompt, [r"Totalt", r"Total"], currency_pattern=r"(?:kr|nok)")
    if amount_incl_vat is None:
        amount_incl_vat = _extract_first_amount(prompt)

    invoice_date = _extract_named_date(prompt, [r"fakturadato", r"invoice date", r"date de facture"])
    due_date = _extract_named_date(prompt, [r"forfallsdato", r"due date", r"date d['’]echeance"])
    vat_rate_match = re.search(r"(?:MVA|IVA|TVA)\s*(\d+(?:[.,]\d+)?)\s*%", prompt, re.IGNORECASE)
    vat_rate = normalize_amount(vat_rate_match.group(1)) if vat_rate_match else (25 if "25" in normalized_prompt else None)

    return _build_task(
        TaskType.CREATE_SUPPLIER_INVOICE,
        prompt,
        {
            "supplierName": supplier_name,
            "organizationNumber": _extract_org_number(prompt),
            "invoiceNumber": _extract_invoice_number(prompt),
            "amountInclVat": amount_incl_vat,
            "description": description,
            "accountNumber": account_number,
            "vatRate": vat_rate,
            "invoiceDate": invoice_date,
            "dueDate": due_date,
        },
        ["Create supplier if missing", "Register supplier invoice with incoming VAT"],
        "Prompt asks to register a supplier invoice.",
    )


def _match_reverse_payment(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    reversal_tokens = (
        "returned by the bank",
        "reverse the payment",
        "a ete retourne par la banque",
        "annulez le paiement",
        "fue devuelto por el banco",
        "revierta el pago",
        "importe pendiente",
        "foi devolvido pelo banco",
        "reverta o pagamento",
        "wurde von der bank zuruckgebucht",
        "stornieren sie die zahlung",
        "ble returnert av banken",
        "reverser betalingen",
        "tilbakefort av banken",
        "stornere betalingen",
    )
    if not any(token in normalized_prompt for token in reversal_tokens):
        return None

    return _build_task(
        TaskType.REVERSE_PAYMENT,
        prompt,
        {
            "customerName": _extract_party_name(prompt, ["customer", "kunden?", "cliente", "client"]),
            "organizationNumber": _extract_org_number(prompt),
            "amount": _extract_first_amount(prompt),
            "description": _extract_quoted_values(prompt)[0] if _extract_quoted_values(prompt) else "",
        },
        ["Reverse payment voucher for invoice"],
        "Prompt asks to reverse a returned customer payment so the invoice becomes outstanding again.",
    )


def _match_register_payment(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in (
            "utestaende faktura",
            "register full betaling",
            "register payment",
            "registrer full betaling",
            "factura pendiente",
            "registre el pago completo",
            "fatura pendente",
            "registe o pagamento completo",
            "facture impayee",
            "enregistrez le paiement complet",
            "offene rechnung",
            "vollstandige zahlung",
        )
    ):
        return None

    if any(token in normalized_prompt for token in ("auftrag", "order", "wandeln", "convert")):
        return None

    return _build_task(
        TaskType.REGISTER_PAYMENT,
        prompt,
        {
            "organizationNumber": _extract_org_number(prompt),
            "amount": _extract_first_amount(prompt),
            "description": _extract_quoted_values(prompt)[0] if _extract_quoted_values(prompt) else "",
        },
        ["Register payment on outstanding invoice"],
        "Prompt asks to register a full customer payment.",
    )


def _match_product(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if "erstellen sie" in normalized_prompt and "produkt" in normalized_prompt:
        normalized_prompt = f"create product {normalized_prompt}"
    if not re.search(r"\b(?:create|crea|crie|opprett|lag|legen sie|creez|cree|crÃ©ez)\b.*\b(?:product\w*|produkt\w*|producto\w*|produit\w*)\b", normalized_prompt):
        return None
    if any(
        token in normalized_prompt
        for token in (
            "invoice",
            "rechnung",
            "fatura",
            "factura",
            "facture",
            "faktura",
            "order",
            "auftrag",
            "payment",
            "dimension",
            "accounting dimension",
        )
    ):
        return None

    quoted_values = _extract_quoted_values(prompt)
    name = quoted_values[0] if quoted_values else _extract_name_after(
        prompt,
        [
            r'product\s+"([^"]+)"',
            r'produkt(?:et)?\s+"([^"]+)"',
            r'producto\s+"([^"]+)"',
            r'produit\s+"([^"]+)"',
        ],
    )
    number_match = re.search(r"\b(?:product number|produktnummer|numero de producto|num\S*ro de produit)\s+(\d+)\b", prompt, re.IGNORECASE)
    vat_match = re.search(r"(\d+(?:[.,]\d+)?)\s*%", prompt)
    vat_rate = None
    if vat_match:
        vat_rate = int(normalize_amount(vat_match.group(1)))
    elif any(token in normalized_prompt for token in ("books", "book", "livres", "buch", "boker")):
        vat_rate = 0

    entities: dict[str, Any] = {
        "name": name,
        "number": number_match.group(1) if number_match else "",
        "priceExcludingVatCurrency": _extract_first_amount(prompt),
    }
    if vat_rate is not None:
        entities["vatRate"] = vat_rate

    return _build_task(
        TaskType.CREATE_PRODUCT,
        prompt,
        entities,
        ["Create product"],
        "Prompt asks to create a product with a number and sales price.",
    )


def _match_payroll(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if any(
        token in normalized_prompt
        for token in ("cloture mensuelle", "month-end close", "month end close", "arsoppgjor", "year-end close", "grand livre", "libro mayor")
    ):
        return None
    has_payroll_token = any(token in normalized_prompt for token in ("payroll", "nomina", "salario", "salaire", "lonn"))
    if not has_payroll_token and not re.search(r"\b(?:paie|lonn?|grunnlonn?|grunnlona|grunnlon)\b", normalized_prompt):
        return None

    employee_match = re.search(r"(?:de|for|para)\s+([^(]+?)\s*\(([^)]+@[^)]+)\)", prompt, re.IGNORECASE)
    amounts = re.findall(r"(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)\b", prompt, re.IGNORECASE)
    if len(amounts) < 2 or (not employee_match and not _extract_email(prompt)):
        return None

    return _build_task(
        TaskType.RUN_PAYROLL,
        prompt,
        {
            "employeeName": _clean_text(employee_match.group(1)) if employee_match else "",
            "employeeEmail": employee_match.group(2).strip() if employee_match else _extract_email(prompt),
            "baseSalary": normalize_amount(amounts[0]),
            "bonusAmount": normalize_amount(amounts[1]),
        },
        ["Run payroll", "Add base salary", "Add one-time bonus"],
        "Prompt asks to execute payroll for one employee with base salary and a one-time bonus.",
    )


def _match_travel_expense(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    delete_tokens = (
        "delete travel expense",
        "delete the travel expense",
        "slett reiseregning",
        "slett reiserekning",
        "supprimez la note de frais",
        "loschen sie die reisekostenabrechnung",
        "apague a despesa de viagem",
        "elimine el gasto de viaje",
    )
    if any(token in normalized_prompt for token in delete_tokens):
        quoted_values = _extract_quoted_values(prompt)
        return _build_task(
            TaskType.DELETE_TRAVEL_EXPENSE,
            prompt,
            {"title": quoted_values[0] if quoted_values else ""},
            ["Delete travel expense"],
            "Prompt asks to delete a travel expense by title.",
        )

    travel_tokens = (
        "travel expense",
        "reiseregning",
        "reiserekning",
        "reisekostenabrechnung",
        "note de frais",
        "despesa de viagem",
        "gasto de viaje",
        "gastos de viaje",
        "nota de gastos",
    )
    if not any(token in normalized_prompt for token in travel_tokens):
        return None

    quoted_values = _extract_quoted_values(prompt)
    title = quoted_values[0] if quoted_values else ""
    employee_match = re.search(r"(?:for|pour|para|f\S+r)\s+([^(]+?)\s*\(([^)]+@[^)]+)\)", prompt, re.IGNORECASE)
    days_match = re.search(r"\b(\d+)\s+(?:days?|jours?|dager|dagar|tage|dias?)\b", normalized_prompt, re.IGNORECASE)
    per_diem_rate_match = re.search(
        r"(?:daily rate|taux journalier|tagessatz|dagsats|dagssats|taxa diaria|tarifa diaria)\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)\b",
        normalized_prompt,
        re.IGNORECASE,
    )
    flight_match = re.search(
        r"(?:flight ticket|billet d avion|flugticket|flybillett|bilhete de aviao|billete de avion)\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)\b",
        normalized_prompt,
        re.IGNORECASE,
    )
    taxi_match = re.search(r"(?:taxi|taxi)\s+(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)\b", normalized_prompt, re.IGNORECASE)

    if not title and not employee_match:
        return None

    travel_costs: list[dict[str, Any]] = []
    if flight_match:
        travel_costs.append({"comment": "Flight ticket", "amount": normalize_amount(flight_match.group(1))})
    if taxi_match:
        travel_costs.append({"comment": "Taxi", "amount": normalize_amount(taxi_match.group(1))})

    entities: dict[str, Any] = {
        "title": title or "Travel expense",
        "employeeName": _clean_text(employee_match.group(1)) if employee_match else "",
        "employeeEmail": employee_match.group(2).strip() if employee_match else _extract_email(prompt),
        "destination": _clean_text(title.split(" ")[-1]) if title else "",
    }
    if days_match:
        entities["perDiemDays"] = int(days_match.group(1))
    if per_diem_rate_match:
        entities["perDiemRate"] = normalize_amount(per_diem_rate_match.group(1))
    if travel_costs:
        entities["travelCosts"] = travel_costs

    return _build_task(
        TaskType.CREATE_TRAVEL_EXPENSE,
        prompt,
        entities,
        ["Create travel expense", "Add per diem", "Add travel costs"],
        "Prompt asks to register a travel expense with per diem and expense lines.",
    )


def _match_custom_dimension_voucher(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    dimension_tokens = (
        "dimension comptable personnalisee",
        "dimension comptable",
        "dimension contable personalizada",
        "dimension contable",
        "dimensao contabilistica personalizada",
        "dimensao contabilistica",
        "custom accounting dimension",
        "accounting dimension",
        "kostsenter",
        "regnskapsdimensjon",
        "rekneskapsdimensjon",
    )
    if not any(token in normalized_prompt for token in dimension_tokens):
        return None

    quoted_values = _extract_quoted_values(prompt)
    if not quoted_values:
        return None

    dimension_name = quoted_values[0]
    voucher_dimension_value = (
        _extract_name_after(
            prompt,
            [
                r'valeur de dimension\s+"([^"]+)"',
                r'dimension value\s+"([^"]+)"',
                r'dimensjonsverdi\s+"([^"]+)"',
                r'valor de dimensi\S*n\s+"([^"]+)"',
            ],
        )
        or (quoted_values[-1] if len(quoted_values) > 1 else "")
    )
    dimension_values = _dedupe_preserve_order(quoted_values[1:])

    return _build_task(
        TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER,
        prompt,
        {
            "dimensionName": dimension_name,
            "dimensionValues": dimension_values,
            "voucherAccount": _extract_account_number(prompt),
            "voucherAmount": _extract_first_amount(prompt),
            "voucherDimensionValue": voucher_dimension_value,
        },
        ["Create custom accounting dimension", "Create dimension values", "Create voucher posting"],
        "Prompt asks to create a custom accounting dimension and post a voucher linked to one dimension value.",
    )


def _match_credit_note(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    credit_note_patterns = (
        "nota de credito",
        "credit note",
        "credit memo",
        "create credit",
        "reclam",
        "avoir",
        "kreditnota",
        "kredittnota",
    )
    if not any(token in normalized_prompt for token in credit_note_patterns):
        return None

    quoted_values = _extract_quoted_values(prompt)
    return _build_task(
        TaskType.ISSUE_CREDIT_NOTE,
        prompt,
        {
            "organizationNumber": _extract_org_number(prompt),
            "description": quoted_values[0] if quoted_values else "",
            "amount": _extract_first_amount(prompt),
            "comment": "Full credit note",
        },
        ["Create full credit note for original invoice"],
        "Prompt asks to reverse an existing invoice with a full credit note.",
    )


def _match_fixed_price_project_invoice(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in ("fixed price", "precio fijo", "prix forfaitaire", "preco fixo", "festpreis", "fastpris")
    ):
        return None

    quoted_values = _extract_quoted_values(prompt)
    fixed_price_match = re.search(r"(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)\b", prompt, re.IGNORECASE)
    percentage_matches = re.findall(r"(\d+(?:[.,]\d+)?)\s*%", prompt)
    manager_email = _extract_email(prompt)

    return _build_task(
        TaskType.CREATE_PROJECT_INVOICE,
        prompt,
        {
            "customerName": _extract_party_name(prompt, ["customer", "kunden?", "cliente", "client"]),
            "organizationNumber": _extract_org_number(prompt),
            "projectName": quoted_values[0] if quoted_values else "",
            "fixedPrice": normalize_amount(fixed_price_match.group(1)) if fixed_price_match else None,
            "invoicePercentage": normalize_amount(percentage_matches[-1]) if percentage_matches else None,
            "managerEmail": manager_email,
        },
        ["Update project fixed price", "Invoice partial amount"],
        "Prompt asks to set a fixed project price and invoice a percentage of it.",
    )


def _match_project_hours_invoice(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in (
            "fatura de projeto",
            "project invoice",
            "projektrechnung",
            "facture de projet",
            "prosjektfaktura",
            "prosjektrekning",
        )
    ):
        return None

    quoted_values = _extract_quoted_values(prompt)
    employee_email = _extract_email(prompt)
    employee_match = (
        re.search(r"para\s+([^(]+?)\s*\(([^)]+@[^)]+)\)", prompt, re.IGNORECASE)
        or re.search(r"f[Ã¼u]r\s+([^(]+?)\s*\(([^)]+@[^)]+)\)", prompt, re.IGNORECASE)
        or re.search(r"for\s+([^(]+?)\s*\(([^)]+@[^)]+)\)", prompt, re.IGNORECASE)
        or re.search(r"pour\s+([^(]+?)\s*\(([^)]+@[^)]+)\)", prompt, re.IGNORECASE)
    )
    hours_match = re.search(r"(\d+(?:[.,]\d+)?)\s+(?:horas|stunden|hours|heures|timer|timar)\b", normalized_prompt, re.IGNORECASE)
    rate_match = re.search(r"(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK\s*/?\s*h|kr\s*/\s*t)", prompt, re.IGNORECASE)
    customer_match = (
        re.search(r'do projeto\s+"[^"]+"\s+para\s+(.+?)\s*\((?:[^)]*org[^)]*)\)', prompt, re.IGNORECASE)
        or re.search(r'im projekt\s+"[^"]+"\s+f[Ã¼u]r\s+(.+?)\s*\((?:[^)]*org[^)]*)\)', prompt, re.IGNORECASE)
        or re.search(r'in project\s+"[^"]+"\s+for\s+(.+?)\s*\((?:[^)]*org[^)]*)\)', prompt, re.IGNORECASE)
        or re.search(r'du projet\s+"[^"]+"\s+pour\s+(.+?)\s*\((?:[^)]*org[^)]*)\)', prompt, re.IGNORECASE)
    )

    entities = {
        "employeeName": _clean_text(employee_match.group(1)) if employee_match else "",
        "employeeEmail": employee_match.group(2).strip() if employee_match else employee_email,
        "hours": normalize_amount(hours_match.group(1)) if hours_match else None,
        "activityName": quoted_values[0] if quoted_values else "",
        "projectName": quoted_values[1] if len(quoted_values) > 1 else "",
        "customerName": _clean_text(customer_match.group(1)) if customer_match else "",
        "organizationNumber": _extract_org_number(prompt),
        "hourlyRate": normalize_amount(rate_match.group(1)) if rate_match else None,
    }

    return _build_task(
        TaskType.CREATE_PROJECT_INVOICE,
        prompt,
        entities,
        ["Register project hours", "Invoice project hours"],
        "Prompt asks to register hours and invoice them on a project.",
    )


def _match_project(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    create_project_pattern = r"\b(?:opprett|create|crea|crie|lag|legen sie|creez|cree|créez)\b.*\b(?:project\w*|prosjekt\w*|projekt\w*|projet\w*|projeto\w*|proyecto\w*)\b"
    if not re.search(create_project_pattern, normalized_prompt):
        return None

    if any(
        token in normalized_prompt
        for token in (
            "invoice",
            "rechnung",
            "fatura",
            "factura",
            "facturez",
            "faktura",
            "festpreis",
            "fixed price",
            "prix forfaitaire",
            "offer letter",
            "tilbud om stilling",
            "tilbudsbrev",
            "arbeidskontrakt",
            "hovudboka",
            "hovedboken",
            "hauptbuch",
            "storst auke",
            "storst okning",
            "greatest increase",
            "mayor incremento",
            "maior aumento",
            "plus forte hausse",
            "internt prosjekt",
            "internes projekt",
        )
    ):
        return None

    quoted_values = _extract_quoted_values(prompt)
    manager_name, manager_email = _extract_project_manager(prompt)

    entities = {
        "name": quoted_values[0] if quoted_values else _extract_name_after(
            prompt,
            [
                r"prosjektet\s+([^,.]+)",
                r"project\s+([^,.]+)",
                r"projet\s+([^,.]+)",
                r"projeto\s+([^,.]+)",
                r"proyecto\s+([^,.]+)",
            ],
        ),
        "customerName": _extract_party_name(prompt, ["customer", "kunden?", "cliente", "client"]),
        "organizationNumber": _extract_org_number(prompt),
        "managerName": manager_name,
        "managerEmail": manager_email,
    }

    start_date = _extract_named_date(
        prompt,
        [r"startdato", r"start date", r"fecha de inicio", r"date de debut", r"startdatum"],
    )
    if start_date:
        entities["startDate"] = start_date

    end_date = _extract_named_date(
        prompt,
        [r"sluttdato", r"end date", r"fecha de fin", r"date de fin", r"sluttdatum"],
    )
    if end_date:
        entities["endDate"] = end_date

    return _build_task(
        TaskType.CREATE_PROJECT,
        prompt,
        entities,
        ["Create project"],
        "Prompt asks to create a project linked to a customer.",
    )


def _match_department(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if any(
        token in normalized_prompt
        for token in ("employee", "ansatt", "tilsett", "mitarbeiter", "employe", "funcionario", "offer letter", "tilbud om stilling", "arbeidskontrakt")
    ):
        return None
    if not re.search(
        r"\b(?:create|crea|crie|opprett|lag|legen sie|erstellen sie|creez|cree)\b.*\b(?:department|departments|departement|departements|avdeling|avdelinger|avdelingar|abteilung|abteilungen|departamento|departamentos)\b",
        normalized_prompt,
    ):
        return None

    quoted_values = _extract_quoted_values(prompt)
    if quoted_values:
        entities: dict[str, Any] | list[dict[str, Any]]
        if len(quoted_values) == 1:
            entities = {"name": quoted_values[0]}
            actions = [f"Create department {quoted_values[0]}"]
            summary = "Prompt asks to create one department."
        else:
            entities = [{"name": value} for value in quoted_values]
            actions = [f"Create department {value}" for value in quoted_values]
            summary = "Prompt asks to create multiple departments."
        return NormalizedTask(
            task_type=TaskType.CREATE_DEPARTMENT,
            language=_detect_language(normalized_prompt),
            entities=entities,
            actions=actions,
            constraints={},
            confidence=0.98,
            missing_fields=[],
            raw_reasoning_summary=summary,
        )

    name = _extract_name_after(
        prompt,
        [
            r"department\s*:\s*([^,.]+)",
            r"department\s+([^,.]+)",
            r"avdeling\s+([^,.]+)",
            r"avdelingar\s+([^,.]+)",
            r"abteilung\s+([^,.]+)",
        ],
    )
    if not name:
        return None

    return _build_task(
        TaskType.CREATE_DEPARTMENT,
        prompt,
        {"name": name},
        [f"Create department {name}"],
        "Prompt asks to create one department.",
    )


def _parse_invoice_lines(prompt: str) -> list[dict]:
    line_pattern = re.compile(
        r"([^,(]+?)\s*\((\d+)\)\s*(?:a|for|til|zu|à)\s*(\d[\d .]*(?:[.,]\d+)?)\s*(?:NOK|kr)(?:\s*(?:com|with|mit|med)\s*(\d+)\s*%)?",
        re.IGNORECASE,
    )

    line_items = []
    for description, number, price, vat_rate in line_pattern.findall(prompt):
        cleaned_description = re.sub(r"^(?:e|and|und|et|y)\s+", "", _clean_text(description), flags=re.IGNORECASE)
        cleaned_description = re.sub(
            r"^.*(?:avec les produits|avec le produit|mit den produkten|mit dem produkt|with the products|with products?|product lines?:|linhas de produto:?|lineas de producto:?|products?|produktlinjer?:?)\s+",
            "",
            cleaned_description,
            flags=re.IGNORECASE,
        )
        if not cleaned_description:
            cleaned_description = f"Product {number}"
        parsed_vat_rate = int(vat_rate) if vat_rate else 25
        if not vat_rate:
            local_vat_match = re.search(
                rf"\({re.escape(number)}\)\s*[^,;\n]{{0,120}}?\b(\d+)\s*%",
                prompt,
                re.IGNORECASE,
            )
            if local_vat_match:
                parsed_vat_rate = int(local_vat_match.group(1))
        line_items.append(
            {
                "description": cleaned_description,
                "productNumber": number,
                "count": 1,
                "unitPriceExcludingVatCurrency": normalize_amount(price),
                "vatRate": parsed_vat_rate,
                "vatTypeId": VAT_RATE_TO_TYPE.get(parsed_vat_rate, 1),
            }
        )
    return line_items


def _match_invoice(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(token in normalized_prompt for token in ("invoice", "rechnung", "fatura", "factura", "facture", "faktura")):
        return None

    if any(
        token in normalized_prompt
        for token in (
            "project lifecycle",
            "projektzyklus",
            "ciclo de vida completo del proyecto",
            "ciclo de vida completo do projeto",
            "cycle de vie complet du projet",
            "prosjektsyklusen",
        )
    ):
        return None

    if any(
        token in normalized_prompt
        for token in (
            "returned by the bank",
            "reverse the payment",
            "fue devuelto por el banco",
            "revierta el pago",
            "annulez le paiement",
            "reverta o pagamento",
            "zuruckgebucht",
            "stornieren sie die zahlung",
            "ble returnert av banken",
            "reverser betalingen",
        )
    ):
        return None

    customer_name = _extract_party_name(prompt, ["customer", "kunden?", "cliente", "client"])
    organization_number = _extract_org_number(prompt)
    line_items = _parse_invoice_lines(prompt)
    quoted_values = _extract_quoted_values(prompt)

    if line_items:
        return _build_task(
            TaskType.CREATE_INVOICE,
            prompt,
            {
                "customerName": customer_name,
                "organizationNumber": organization_number,
                "lineItems": line_items,
                "registerPaymentAfterCreate": any(
                    token in normalized_prompt
                    for token in (
                        "vollstandige zahlung",
                        "full payment",
                        "registrer betaling",
                        "register payment",
                        "registe o pagamento completo",
                        "pagamento integral",
                        "registre el pago completo",
                        "enregistrez le paiement complet",
                        "paiement integral",
                    )
                ),
            },
            ["Create invoice with product lines"],
            "Prompt asks to create an invoice with explicit product lines.",
        )

    if customer_name or organization_number:
        vat_rate = 0 if any(token in normalized_prompt for token in ("ohne mwst", "uten mva", "sem iva", "0 %")) else 25
        description = quoted_values[0] if quoted_values else _extract_name_after(
            prompt,
            [
                r"betrifft\s+([^,.]+)",
                r"for\s+\"?([^\".]+)\"?",
                r"gjelder\s+\"?([^\".]+)\"?",
                r"refere-se a\s+([^,.]+)",
                r"corresponde a\s+([^,.]+)",
                r"concerne\s+([^,.]+)",
            ],
        )
        return _build_task(
            TaskType.CREATE_INVOICE,
            prompt,
            {
                "customerName": customer_name,
                "organizationNumber": organization_number,
                "amount": _extract_first_amount(prompt),
                "description": description,
                "vatRate": vat_rate,
                "sendToCustomer": any(
                    token in normalized_prompt for token in ("senden", "send invoice", "enviar", "envie")
                ),
                "registerPaymentAfterCreate": any(
                    token in normalized_prompt
                    for token in (
                        "vollstandige zahlung",
                        "full payment",
                        "registrer betaling",
                        "register payment",
                        "registe o pagamento completo",
                        "pagamento integral",
                        "registre el pago completo",
                        "enregistrez le paiement complet",
                        "paiement integral",
                    )
                ),
            },
            ["Create invoice"],
            "Prompt asks to create a direct invoice.",
        )

    return None


def _match_customer(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not re.search(r"\b(?:crea|create|opprett|lag|crie|creez|cree|créez|erstellen sie)\b.*\b(?:cliente|customer|kunde|kunden|client)\b", normalized_prompt):
        return None

    name = _extract_name_after(
        prompt,
        [
            r"cliente\s+(.+?)\s+con\s+n[úu]mero\s+de\s+organizaci[oó]n",
            r"customer\s+(.+?)\s+with\s+organization",
            r"kunde\s+(.+?)\s+med\s+organisasjonsnummer",
            r"kunden\s+(.+?)\s+mit\s+der\s+organisationsnummer",
            r"client\s+(.+?)\s+avec\s+le\s+num\S*ro\s+d['â€™]organisation",
        ],
    )

    address_match = re.search(r"(?:direcci[oó]n|address|adresse)\s+(?:es|is|ist|est)\s+([^,]+),\s*(\d{4})\s+([^.,]+)", prompt, re.IGNORECASE)
    if not name:
        name = _extract_name_after(
            prompt,
            [
                r"cliente\s+(.+?)\s+con\s+(?:n\S*mero|numero)\s+de\s+organizaci\S+",
                r"(?:the\s+)?customer\s+(.+?)\s+with\s+organization",
                r"kunde[n]?\s+(.+?)\s+med\s+organisasjonsnummer",
                r"kunden\s+(.+?)\s+mit\s+(?:der\s+)?organisationsnummer",
                r"client\s+(.+?)\s+avec\s+le\s+num\S*ro\s+d\S*organisation",
            ],
        )

    if any(
        token in normalized_prompt
        for token in (
            "invoice",
            "faktura",
            "factura",
            "facture",
            "rechnung",
            "payment",
            "pago",
            "pagamento",
            "paiement",
            "reminder",
            "recordatorio",
            "rappel",
            "vencida",
            "pendente",
            "impayee",
            "offene rechnung",
        )
    ):
        return None

    postal_address = None
    if address_match:
        postal_address = {
            "addressLine1": _clean_text(address_match.group(1)),
            "postalCode": address_match.group(2),
            "city": _clean_text(address_match.group(3)),
        }

    if not name and ("cliente" in normalized_prompt or "kunden" in normalized_prompt or "client" in normalized_prompt):
        fallback_name_match = re.search(
            r"(?:cliente|kunden?|client)\s+(.+?)\s+(?:con\s+(?:numero|n\S*mero)\s+de\s+organizaci\S*n|mit\s+der\s+organisationsnummer|avec\s+le\s+num\S*ro\s+d\S*organisation)",
            prompt,
            re.IGNORECASE,
        )
        if fallback_name_match:
            name = _clean_text(fallback_name_match.group(1))

    if not postal_address:
        fallback_address_match = re.search(
            r"(?:direcci\S*n|address|adresse)\s+(?:es|is|ist|est)\s+([^,]+),\s*(\d{4})\s+([^.,]+)",
            prompt,
            re.IGNORECASE,
        )
        if fallback_address_match:
            postal_address = {
                "addressLine1": _clean_text(fallback_address_match.group(1)),
                "postalCode": fallback_address_match.group(2),
                "city": _clean_text(fallback_address_match.group(3)),
            }

    entities: dict[str, Any] = {
        "name": name,
        "organizationNumber": _extract_org_number(prompt),
        "email": _extract_email(prompt),
    }
    if postal_address:
        entities["postalAddress"] = postal_address

    return _build_task(
        TaskType.CREATE_CUSTOMER,
        prompt,
        entities,
        ["Create customer"],
        "Prompt explicitly asks to create a customer.",
    )


def _match_employee(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(token in normalized_prompt for token in ("employee", "ansatt", "tilsett", "mitarbeiter", "empleado", "employe", "funcionario")):
        return None

    full_name = _extract_name_after(
        prompt,
        [
            r"namens\s+([^,]+)",
            r"llamado\s+([^,]+)",
            r"chamado\s+([^,]+)",
            r"med navn\s+([^,]+)",
            r"heiter\s+([^,]+)",
            r"heter\s+([^,]+)",
            r"nomm\S*\s+([^,]+)",
            r"named\s+([^,]+)",
            r"kjaere\s+([^,]+)",
        ],
    )
    if not full_name:
        full_name = _extract_name_after(
            normalized_prompt,
            [
                r"heiter\s+([^,]+)",
                r"heter\s+([^,]+)",
                r"nomm\S*\s+([^,]+)",
                r"named\s+([^,]+)",
                r"kjaere\s+([^,]+)",
            ],
        ).title()
    first_name, last_name = _split_name(full_name)

    user_type = "STANDARD"
    if any(token in normalized_prompt for token in ("kontoadministrator", "administrator", "admin")):
        user_type = "EXTENDED"
    elif "ingen tilgang" in normalized_prompt or "no access" in normalized_prompt:
        user_type = "NO_ACCESS"

    entities = {
        "firstName": first_name,
        "lastName": last_name,
        "email": _extract_email(prompt),
        "userType": user_type,
    }

    date_of_birth = _extract_named_date(
        normalized_prompt,
        [
            r"geboren am",
            r"nacido el",
            r"born on",
            r"born",
            r"f(?:odt|odd)",
            r"fodselsdato",
            r"dato de nascimento",
            r"nascido em",
            r"n\S*\s+le",
        ],
    )
    if date_of_birth:
        entities["dateOfBirth"] = date_of_birth

    start_date = _extract_named_date(
        normalized_prompt,
        [
            r"startdatum",
            r"fecha de inicio",
            r"start date",
            r"startdato",
            r"med startdato",
            r"date de d\S*but",
            r"tiltredelse",
            r"data de inicio",
        ],
    )
    if start_date:
        entities["startDate"] = start_date

    department_name = _extract_department_name(prompt)
    if department_name:
        entities["departmentName"] = department_name

    employment_percentage_match = re.search(r"stillingsprosent\s*:?\s*(\d+(?:[.,]\d+)?)\s*%", prompt, re.IGNORECASE)
    if employment_percentage_match:
        entities["employmentPercentage"] = normalize_amount(employment_percentage_match.group(1))

    annual_salary = _extract_labeled_amount(prompt, [r"arslonn", r"annual salary", r"salaire annuel"], currency_pattern=r"(?:kr|nok)")
    if annual_salary is not None:
        entities["annualSalary"] = annual_salary

    hours_per_day_match = re.search(r"arbeidstid\s*:?\s*(\d+(?:[.,]\d+)?)\s*timer\s+per\s+dag", prompt, re.IGNORECASE)
    if hours_per_day_match:
        entities["hoursPerDay"] = normalize_amount(hours_per_day_match.group(1))

    return _build_task(
        TaskType.CREATE_EMPLOYEE,
        prompt,
        entities,
        ["Create employee"],
        "Prompt asks to create a new employee.",
    )


def _match_employee_offer_letter(prompt: str, normalized_prompt: str) -> NormalizedTask | None:
    if not any(
        token in normalized_prompt
        for token in ("tilbud om stilling", "arbeidskontrakt", "tilbudsbrev", "offer letter", "carta de oferta")
    ):
        return None

    full_name = _extract_name_after(
        prompt,
        [
            r"arbeidstaker:\s*([^,\n]+)",
            r"employee:\s*([^,\n]+)",
            r"empleado:\s*([^,\n]+)",
            r"funcionario:\s*([^,\n]+)",
            r"kjaere\s+([^,\n]+)",
            r"cher[e]?\s+([^,\n]+)",
            r"dear\s+([^,\n]+)",
        ],
    )
    first_name, last_name = _split_name(full_name)
    if not first_name:
        return None

    email = _extract_email(prompt)
    entities: dict[str, Any] = {
        "firstName": first_name,
        "lastName": last_name,
        "email": email,
        "userType": "STANDARD" if email else "NO_ACCESS",
    }

    date_of_birth = _extract_named_date(prompt, [r"fodselsdato", r"date of birth", r"dato de nascimento"])
    if date_of_birth:
        entities["dateOfBirth"] = date_of_birth

    start_date = _extract_named_date(prompt, [r"tiltredelse", r"start date", r"data de inicio"])
    if start_date:
        entities["startDate"] = start_date

    department_name = _extract_department_name(prompt)
    if department_name:
        entities["departmentName"] = department_name

    employment_percentage_match = re.search(r"stillingsprosent\s*:?\s*(\d+(?:[.,]\d+)?)\s*%", prompt, re.IGNORECASE)
    if employment_percentage_match:
        entities["employmentPercentage"] = normalize_amount(employment_percentage_match.group(1))

    annual_salary = _extract_labeled_amount(prompt, [r"arslonn", r"annual salary", r"salaire annuel"], currency_pattern=r"(?:kr|nok)")
    if annual_salary is not None:
        entities["annualSalary"] = annual_salary

    hours_per_day_match = re.search(r"arbeidstid\s*:?\s*(\d+(?:[.,]\d+)?)\s*timer\s+per\s+dag", prompt, re.IGNORECASE)
    if hours_per_day_match:
        entities["hoursPerDay"] = normalize_amount(hours_per_day_match.group(1))

    return _build_task(
        TaskType.CREATE_EMPLOYEE,
        prompt,
        entities,
        ["Create employee from offer letter", "Set employment details", "Set standard time"],
        "Prompt plus attachment contain an offer letter that should be turned into a new employee with employment details.",
    )


DETERMINISTIC_MATCHERS = (
    _match_bank_reconciliation,
    _match_project_lifecycle_v2,
    _match_project_lifecycle,
    _match_receipt_expense,
    _match_fx_payment,
    _match_year_end_close,
    _match_month_end_close,
    _match_ledger_growth_analysis,
    _match_ledger_error_correction,
    _match_reminder_workflow,
    _match_supplier_invoice,
    _match_supplier,
    _match_reverse_payment,
    _match_register_payment,
    _match_travel_expense,
    _match_product,
    _match_payroll,
    _match_custom_dimension_voucher,
    _match_credit_note,
    _match_fixed_price_project_invoice,
    _match_project_hours_invoice,
    _match_employee_offer_letter,
    _match_project,
    _match_department,
    _match_invoice,
    _match_customer,
    _match_employee,
)


def parse_task_rule_based(prompt: str, file_text: str = "") -> NormalizedTask | None:
    combined_prompt = prompt if not file_text else f"{prompt}\n\n{file_text}"
    normalized_prompt = _normalize_for_match(combined_prompt)
    for matcher in DETERMINISTIC_MATCHERS:
        task = matcher(combined_prompt, normalized_prompt)
        if task:
            logger.info("deterministic_task_parsed", task_type=task.task_type, confidence=task.confidence)
            return task
    return None


def parse_task_with_gemini(prompt: str, file_text: str = "") -> NormalizedTask:
    task = parse_task_rule_based(prompt, file_text=file_text)
    if task:
        return task

    if settings.gemini_api_key:
        client = genai.Client(api_key=settings.gemini_api_key)
    else:
        client = genai.Client()

    combined_prompt = f"User Request:\n{prompt}"
    if file_text:
        combined_prompt += f"\n\nAttached File Content:\n{file_text}"

    logger.debug("calling_gemini", prompt_length=len(combined_prompt))

    import time

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=[
                    types.Content(role="user", parts=[types.Part.from_text(text=combined_prompt)])
                ],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            break
        except Exception as exc:
            if attempt < max_retries - 1:
                logger.warning("gemini_rate_limit_encountered", attempt=attempt, error=str(exc))
                time.sleep(65)
            else:
                raise ValueError(f"Gemini API Error after {max_retries} retries: {str(exc)}")

    try:
        data = json.loads(response.text)
        task = NormalizedTask(**data)
        logger.info(
            "gemini_parsed_task",
            task_type=task.task_type,
            entities=list(task.entities.keys()) if isinstance(task.entities, dict) else "list",
            confidence=task.confidence,
        )
        return task
    except Exception as exc:
        logger.error("gemini_parse_failed", raw_response=response.text[:500], error=str(exc))
        raise ValueError(f"Failed to parse Gemini output: {str(exc)}")
