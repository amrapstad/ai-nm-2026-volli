import json
from pathlib import Path

import pytest

from app.files.attachment_reader import parse_attachments
from app.llm.gemini_parser import parse_task_rule_based, parse_task_with_gemini
from app.models import SolveRequest
from app.planning.normalization import refine_task
from app.planning.task_schema import NormalizedTask, TaskType


def _task_from_payload(stem: str):
    payload_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / f"payload_{stem}.json"
    request = SolveRequest.model_validate(json.loads(payload_path.read_text(encoding="utf-8")))
    file_text = parse_attachments(request.files)
    return parse_task_with_gemini(request.prompt, file_text=file_text)


def test_refine_task_dates():
    task = NormalizedTask(
        task_type=TaskType.CREATE_EMPLOYEE,
        language="en",
        entities={"startDate": "01.12.2025", "amount": "1.000,50"},
        actions=[],
        confidence=0.9,
        raw_reasoning_summary="Test",
    )
    refined = refine_task(task)
    assert refined.entities["startDate"] == "2025-12-01"
    assert refined.entities["amount"] == 1000.50


def test_refine_task_supports_list_entities():
    task = NormalizedTask(
        task_type=TaskType.CREATE_DEPARTMENT,
        language="en",
        entities=[
            {"name": "Utvikling", "startDate": "01.12.2025"},
            {"name": "Lager", "amount": "1.250,00"},
        ],
        actions=[],
        confidence=0.9,
        raw_reasoning_summary="Test",
    )
    refined = refine_task(task)
    assert refined.entities[0]["startDate"] == "2025-12-01"
    assert refined.entities[1]["amount"] == 1250.0


def test_parse_employee_prompt_without_llm():
    task = parse_task_with_gemini(
        "Wir haben einen neuen Mitarbeiter namens Leonie Becker, geboren am 17. January 1996. "
        "Bitte legen Sie ihn als Mitarbeiter mit der E-Mail leonie.becker@example.org und dem Startdatum 12. January 2026 an."
    )
    assert task.task_type == TaskType.CREATE_EMPLOYEE
    assert task.entities["firstName"] == "Leonie"
    assert task.entities["lastName"] == "Becker"
    assert task.entities["email"] == "leonie.becker@example.org"
    assert task.entities["dateOfBirth"] == "1996-01-17"
    assert task.entities["startDate"] == "2026-01-12"


def test_parse_nynorsk_employee_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_224421.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_EMPLOYEE
    assert task.entities["firstName"] == "Gunnhild"
    assert task.entities["lastName"] == "Eide"
    assert task.entities["email"] == "gunnhild.eide@example.org"
    assert task.entities["dateOfBirth"] == "1997-06-21"
    assert task.entities["startDate"] == "2026-06-28"


def test_parse_french_employee_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_225032.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_EMPLOYEE
    assert task.entities["firstName"] == "Manon"
    assert task.entities["lastName"] == "Thomas"
    assert task.entities["email"] == "manon.thomas@example.org"
    assert task.entities["dateOfBirth"] == "1981-12-14"
    assert task.entities["startDate"] == "2026-01-22"


def test_parse_multiline_invoice_prompt_without_misrouting():
    task = parse_task_with_gemini(
        "Crie uma fatura para o cliente Estrela Lda (org. n.Âº 861308820) com trÃªs linhas de produto: "
        "ServiÃ§o de rede (8944) a 1750 NOK com 25 % IVA, "
        "Design web (9095) a 3900 NOK com 15 % IVA (alimentos), "
        "e RelatÃ³rio de anÃ¡lise (8952) a 10550 NOK com 0 % IVA (isento)."
    )
    assert task.task_type == TaskType.CREATE_INVOICE
    assert task.entities["organizationNumber"] == "861308820"
    assert len(task.entities["lineItems"]) == 3
    assert task.entities["lineItems"][0]["productNumber"] == "8944"
    assert task.entities["lineItems"][1]["vatRate"] == 15
    assert task.entities["lineItems"][2]["vatRate"] == 0


def test_parse_recent_invoice_prompt_is_not_misparsed_as_product():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_225321.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_INVOICE
    assert task.entities["organizationNumber"] == "829487888"
    assert len(task.entities["lineItems"]) == 3


def test_parse_fixed_price_project_invoice_requires_fixed_price_language():
    task = parse_task_with_gemini(
        'Establezca un precio fijo de 313600 NOK en el proyecto "TransformaciÃ³n digital" '
        "para Luna SL (org. nÂº 946144177). El director del proyecto es AndrÃ©s HernÃ¡ndez "
        "(andres.hernandez@example.org). Facture al cliente el 75 % del precio fijo como pago parcial."
    )
    assert task.task_type == TaskType.CREATE_PROJECT_INVOICE
    assert task.entities["projectName"] == "TransformaciÃ³n digital"
    assert task.entities["fixedPrice"] == 313600.0
    assert task.entities["invoicePercentage"] == 75.0


def test_parse_customer_prompt_captures_address():
    task = parse_task_with_gemini(
        "Crea el cliente RÃ­o Verde SL con nÃºmero de organizaciÃ³n 975181626. "
        "La direcciÃ³n es Solveien 97, 3015 Drammen. Correo: post@rio.no."
    )
    assert task.task_type == TaskType.CREATE_CUSTOMER
    assert task.entities["name"] == "RÃ­o Verde SL"
    assert task.entities["organizationNumber"] == "975181626"
    assert task.entities["email"] == "post@rio.no"
    assert task.entities["postalAddress"] == {
        "addressLine1": "Solveien 97",
        "postalCode": "3015",
        "city": "Drammen",
    }


def test_parse_payroll_prompt_without_llm():
    task = parse_task_with_gemini(
        "ExÃ©cutez la paie de ChloÃ© Dubois (chloe.dubois@example.org) pour ce mois. "
        "Le salaire de base est de 58350 NOK. Ajoutez une prime unique de 9300 NOK en plus du salaire de base."
    )
    assert task.task_type == TaskType.RUN_PAYROLL
    assert task.entities["employeeEmail"] == "chloe.dubois@example.org"
    assert task.entities["baseSalary"] == 58350.0
    assert task.entities["bonusAmount"] == 9300.0


def test_parse_portuguese_payroll_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_232730.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.RUN_PAYROLL
    assert task.language == "pt"
    assert task.entities["employeeEmail"] == "maria.almeida@example.org"
    assert task.entities["baseSalary"] == 33550.0
    assert task.entities["bonusAmount"] == 14400.0


def test_parse_nynorsk_payroll_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260322_005955.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.RUN_PAYROLL
    assert task.language == "no"
    assert task.entities["employeeEmail"] == "sigrid.brekke@example.org"
    assert task.entities["baseSalary"] == 34950.0
    assert task.entities["bonusAmount"] == 15350.0


def test_parse_order_invoice_payment_prompt_with_german_product_lines():
    task = parse_task_with_gemini(
        "Erstellen Sie einen Auftrag fÃ¼r den Kunden Sonnental GmbH (Org.-Nr. 904562262) "
        "mit den Produkten Netzwerkdienst (5874) zu 9150 NOK und Wartung (8734) zu 22150 NOK. "
        "Wandeln Sie den Auftrag in eine Rechnung um und registrieren Sie die vollstÃ¤ndige Zahlung."
    )
    assert task.task_type == TaskType.CREATE_INVOICE
    assert task.entities["customerName"] == "Sonnental GmbH"
    assert task.entities["organizationNumber"] == "904562262"
    assert task.entities["registerPaymentAfterCreate"] is True
    assert len(task.entities["lineItems"]) == 2
    assert task.entities["lineItems"][0]["description"] == "Netzwerkdienst"
    assert task.entities["lineItems"][0]["productNumber"] == "5874"
    assert task.entities["lineItems"][0]["vatRate"] == 25


def test_parse_french_order_invoice_payment_prompt_is_not_misparsed_as_payroll():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_233440.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_INVOICE
    assert task.entities["organizationNumber"] == "841589033"
    assert task.entities["registerPaymentAfterCreate"] is True
    assert len(task.entities["lineItems"]) == 2
    assert task.entities["lineItems"][0]["description"] == "Stockage cloud"
    assert task.entities["lineItems"][1]["description"] == "Conseil en données"


def test_parse_custom_dimension_voucher_prompt_without_llm():
    task = parse_task_with_gemini(
        'CrÃƒÂ©ez une dimension comptable personnalisÃƒÂ©e "Produktlinje" avec les valeurs "Premium" et "Standard". '
        'Puis comptabilisez une piÃƒÂ¨ce sur le compte 7140 pour 13750 NOK, liÃƒÂ©e ÃƒÂ  la valeur de dimension "Premium".'
    )
    assert task.task_type == TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER
    assert task.language == "fr"
    assert task.entities["dimensionName"] == "Produktlinje"
    assert task.entities["dimensionValues"] == ["Premium", "Standard"]
    assert task.entities["voucherAccount"] == 7140
    assert task.entities["voucherAmount"] == 13750.0
    assert task.entities["voucherDimensionValue"] == "Premium"


def test_parse_nynorsk_dimension_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_234705.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER
    assert task.language == "no"
    assert task.entities["dimensionName"] == "Kostsenter"
    assert task.entities["voucherDimensionValue"] == "Kundeservice"


def test_parse_german_fixed_price_project_invoice_without_misrouting():
    task = parse_task_with_gemini(
        'Legen Sie einen Festpreis von 350650 NOK fÃƒÂ¼r das Projekt "ERP-Implementierung" '
        'fÃƒÂ¼r Sonnental GmbH (Org.-Nr. 877407047) fest. Projektleiter ist Finn MÃƒÂ¼ller '
        '(finn.muller@example.org). Stellen Sie dem Kunden 25 % des Festpreises als Meilensteinzahlung in Rechnung.'
    )
    assert task.task_type == TaskType.CREATE_PROJECT_INVOICE
    assert task.language == "de"
    assert task.entities["organizationNumber"] == "877407047"
    assert task.entities["projectName"] == "ERP-Implementierung"
    assert task.entities["fixedPrice"] == 350650.0
    assert task.entities["invoicePercentage"] == 25.0
    assert task.entities["managerEmail"] == "finn.muller@example.org"


def test_parse_norwegian_fixed_price_project_invoice_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_233858.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_PROJECT_INVOICE
    assert task.language == "no"
    assert task.entities["projectName"] == "Automatiseringsprosjekt"
    assert task.entities["fixedPrice"] == 430750.0
    assert task.entities["invoicePercentage"] == 50.0


def test_parse_french_project_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_225031.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_PROJECT
    assert task.entities["name"] == "Migration Lumière"
    assert task.entities["customerName"] == "Lumière SARL"
    assert task.entities["organizationNumber"] == "849572458"
    assert task.entities["managerEmail"] == "nathan.dubois@example.org"


def test_parse_norwegian_supplier_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_232739.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_SUPPLIER
    assert task.language == "no"
    assert task.entities["name"] == "Havbris AS"
    assert task.entities["organizationNumber"] == "840570169"
    assert task.entities["email"] == "faktura@havbris.no"


def test_parse_portuguese_supplier_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_232853.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_SUPPLIER
    assert task.language == "pt"
    assert task.entities["name"] == "Floresta Lda"
    assert task.entities["organizationNumber"] == "981154614"
    assert task.entities["email"] == "faktura@florestalda.no"


def test_parse_english_employee_prompt_with_plain_born_label():
    task = parse_task_with_gemini(
        "We have a new employee named Edward Harris, born 9. November 1987. "
        "Please create him with email edward.harris@example.org and start date 3. April 2026."
    )
    assert task.task_type == TaskType.CREATE_EMPLOYEE
    assert task.entities["firstName"] == "Edward"
    assert task.entities["lastName"] == "Harris"
    assert task.entities["dateOfBirth"] == "1987-11-09"
    assert task.entities["startDate"] == "2026-04-03"


def test_parse_portuguese_employee_prompt_extracts_name_birth_and_start_date():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260322_005921.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_EMPLOYEE
    assert task.language == "pt"
    assert task.entities["firstName"] == "André"
    assert task.entities["lastName"] == "Almeida"
    assert task.entities["dateOfBirth"] == "1992-05-30"
    assert task.entities["startDate"] == "2026-02-04"


@pytest.mark.parametrize(
    ("stem", "task_type"),
    [
        ("20260321_190249", TaskType.REGISTER_RECEIPT_EXPENSE),
        ("20260321_190311", TaskType.MONTH_END_CLOSE),
        ("20260321_190343", TaskType.REGISTER_RECEIPT_EXPENSE),
        ("20260321_190618", TaskType.PROCESS_OVERDUE_INVOICE),
        ("20260321_190907", TaskType.REGISTER_RECEIPT_EXPENSE),
        ("20260321_191038", TaskType.CORRECT_LEDGER_ERRORS),
        ("20260321_191224", TaskType.YEAR_END_CLOSE),
        ("20260321_194213", TaskType.CORRECT_LEDGER_ERRORS),
        ("20260321_194454", TaskType.MONTH_END_CLOSE),
        ("20260321_194826", TaskType.RECONCILE_BANK_STATEMENT),
        ("20260321_195240", TaskType.CREATE_EMPLOYEE),
        ("20260321_195259", TaskType.ANALYZE_LEDGER_GROWTH),
    ],
)
def test_parse_new_saved_payloads_without_llm(stem: str, task_type: str):
    task = _task_from_payload(stem)
    assert task.task_type == task_type


def test_parse_receipt_expense_payload_extracts_item_and_department():
    task = _task_from_payload("20260321_190907")
    assert task.entities["itemName"] == "USB-hub"
    assert task.entities["departmentName"] == "Drift"
    assert task.entities["amountInclVat"] == 2750.0


def test_parse_german_overdue_invoice_payload_extracts_amounts():
    task = _task_from_payload("20260321_190618")
    assert task.entities["reminderChargeAmount"] == 60.0
    assert task.entities["partialPaymentAmount"] == 5000.0


def test_parse_portuguese_year_end_payload_extracts_three_assets():
    task = _task_from_payload("20260321_191224")
    assert len(task.entities["assets"]) == 3
    assert task.entities["assets"][0]["assetAccount"] == 1200
    assert task.entities["taxExpenseAccount"] == 8700
    assert task.entities["taxLiabilityAccount"] == 2920


def test_parse_german_year_end_payload_extracts_three_assets_without_llm():
    task = _task_from_payload("20260321_205246")
    assert task.task_type == TaskType.YEAR_END_CLOSE
    assert len(task.entities["assets"]) == 3
    assert task.entities["assets"][0]["assetAccount"] == 1240
    assert task.entities["prepaidAmount"] == 63850.0


def test_parse_spanish_year_end_payload_extracts_three_assets_without_llm():
    task = _task_from_payload("20260321_205445")
    assert task.task_type == TaskType.YEAR_END_CLOSE
    assert len(task.entities["assets"]) == 3
    assert task.entities["assets"][0]["assetAccount"] == 1210
    assert task.entities["prepaidAmount"] == 23250.0


def test_parse_nynorsk_project_creation_without_llm():
    task = parse_task_with_gemini(
        'Opprett prosjektet "Oppgradering Fjelltopp" knytt til kunden Fjelltopp AS '
        '(org.nr 826557990). Prosjektleiar er TorbjÃƒÂ¸rn StÃƒÂ¸lsvik (torbjrn.stlsvik@example.org).'
    )
    assert task.task_type == TaskType.CREATE_PROJECT
    assert task.language == "no"
    assert task.entities["name"] == "Oppgradering Fjelltopp"
    assert task.entities["customerName"] == "Fjelltopp AS"
    assert task.entities["organizationNumber"] == "826557990"
    assert task.entities["managerEmail"] == "torbjrn.stlsvik@example.org"


def legacy_test_parse_portuguese_direct_invoice_description_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_224035.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_INVOICE
    assert task.entities["organizationNumber"] == "996275205"
    assert task.entities["description"] == "LicenÃ§a de software"


def test_parse_german_customer_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_225105.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_CUSTOMER
    assert task.entities["name"] == "Flussgold GmbH"
    assert task.entities["organizationNumber"] == "952754750"
    assert task.entities["email"] == "post@flussgold.no"
    assert task.entities["postalAddress"] == {
        "addressLine1": "Havnegata 36",
        "postalCode": "9008",
        "city": "Tromsø",
    }

def test_parse_norwegian_credit_note_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_232749.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.ISSUE_CREDIT_NOTE
    assert task.language == "no"
    assert task.entities["organizationNumber"] == "866100829"
    assert task.entities["description"] == "Webdesign"
    assert task.entities["amount"] == 9900.0


def test_parse_multiple_departments_without_llm():
    task = parse_task_with_gemini(
        'Create three departments in Tripletex: "Utvikling", "Lager", and "Regnskap".'
    )
    assert task.task_type == TaskType.CREATE_DEPARTMENT
    assert task.language == "en"
    assert isinstance(task.entities, list)
    assert [entity["name"] for entity in task.entities] == ["Utvikling", "Lager", "Regnskap"]


def test_parse_nynorsk_multiple_departments_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_214648.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_DEPARTMENT
    assert task.language == "no"
    assert isinstance(task.entities, list)
    assert [entity["name"] for entity in task.entities] == ["IT", "HR", "Økonomi"]


def test_parse_recent_reverse_payment_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_224925.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.REVERSE_PAYMENT
    assert task.entities["organizationNumber"] == "937075405"
    assert task.entities["amount"] == 39100.0
    assert task.entities["description"] == "Conseil en données"


def test_parse_german_reverse_payment_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_232822.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.REVERSE_PAYMENT
    assert task.language == "de"
    assert task.entities["organizationNumber"] == "857736672"
    assert task.entities["amount"] == 22350.0
    assert task.entities["description"] == "Systementwicklung"


def test_parse_spanish_reverse_payment_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260321_023020.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.REVERSE_PAYMENT
    assert task.language == "es"
    assert task.entities["organizationNumber"] == "910318144"
    assert task.entities["amount"] == 19250.0
    assert task.entities["description"] == "Almacenamiento en la nube"


def test_parse_supplier_invoice_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_150850.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_SUPPLIER_INVOICE
    assert task.language == "no"
    assert task.entities["supplierName"] == "Stormberg AS"
    assert task.entities["organizationNumber"] == "935090350"
    assert task.entities["invoiceNumber"] == "INV-2026-7530"
    assert task.entities["amountInclVat"] == 27050.0
    assert task.entities["description"] == "kontortjenester (konto 6540)"
    assert task.entities["accountNumber"] == 6540
    assert task.entities["vatRate"] == 25


def test_parse_product_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_220228.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_PRODUCT
    assert task.entities["name"] == "Textbook"
    assert task.entities["number"] == "9036"
    assert task.entities["priceExcludingVatCurrency"] == 33950.0
    assert task.entities["vatRate"] == 0


def test_parse_bokmal_project_prompt_captures_project_manager():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_220446.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_PROJECT
    assert task.entities["name"] == "Integrasjon Havbris"
    assert task.entities["customerName"] == "Havbris AS"
    assert task.entities["organizationNumber"] == "999148387"
    assert task.entities["managerEmail"] == "henrik.degard@example.org"


def test_parse_german_project_hours_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_220749.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_PROJECT_INVOICE
    assert task.entities["employeeEmail"] == "mia.meyer@example.org"
    assert task.entities["hours"] == 18.0
    assert task.entities["activityName"] == "Testing"
    assert task.entities["projectName"] == "Sicherheitsaudit"
    assert task.entities["organizationNumber"] == "934651995"
    assert task.entities["hourlyRate"] == 1400.0


def test_parse_recent_norwegian_project_hours_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_225332.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_PROJECT_INVOICE
    assert task.entities["employeeEmail"] == "tor.johansen@example.org"
    assert task.entities["hours"] == 7.0
    assert task.entities["hourlyRate"] == 1650.0
    assert task.entities["projectName"] == "Plattformintegrasjon"


def test_parse_spanish_register_payment_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_220832.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.REGISTER_PAYMENT
    assert task.entities["organizationNumber"] == "923798498"
    assert task.entities["amount"] == 47900.0
    assert task.entities["description"] == "Horas de consultoría"


def test_parse_french_supplier_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_220957.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_SUPPLIER
    assert task.entities["name"] == "Rivière SARL"
    assert task.entities["organizationNumber"] == "853420409"
    assert task.entities["email"] == "faktura@riviresarl.no"


def test_parse_portuguese_direct_invoice_description_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_224035.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_INVOICE
    assert task.entities["organizationNumber"] == "996275205"
    assert task.entities["description"] == "Licença de software"


def test_parse_nynorsk_invoice_prompt_with_product_lines_without_product_misroute():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260321_023834.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_INVOICE
    assert task.language == "no"
    assert task.entities["organizationNumber"] == "919983299"
    assert len(task.entities["lineItems"]) == 3
    assert task.entities["lineItems"][0]["productNumber"] == "3300"
    assert task.entities["lineItems"][1]["vatRate"] == 15
    assert task.entities["lineItems"][2]["vatRate"] == 0


def test_parse_english_travel_expense_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_224300.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_TRAVEL_EXPENSE
    assert task.language == "en"
    assert task.entities["employeeEmail"] == "charles.harris@example.org"
    assert task.entities["title"] == "Client visit Oslo"
    assert task.entities["perDiemDays"] == 5
    assert task.entities["perDiemRate"] == 800.0
    assert task.entities["travelCosts"] == [
        {"comment": "Flight ticket", "amount": 2300.0},
        {"comment": "Taxi", "amount": 500.0},
    ]


def test_parse_spanish_travel_expense_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260321_012957.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_TRAVEL_EXPENSE
    assert task.language == "es"
    assert task.entities["employeeEmail"] == "paula.gonzalez@example.org"
    assert task.entities["title"] == "Visita cliente Bergen"
    assert task.entities["perDiemDays"] == 4
    assert task.entities["perDiemRate"] == 800.0
    assert task.entities["travelCosts"] == [
        {"comment": "Flight ticket", "amount": 4600.0},
        {"comment": "Taxi", "amount": 250.0},
    ]


def test_parse_nynorsk_project_hours_invoice_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260321_013239.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_PROJECT_INVOICE
    assert task.entities["hours"] == 28.0
    assert task.entities["hourlyRate"] == 1200.0
    assert task.entities["employeeEmail"] == "bjrn.kvamme@example.org"
    assert task.entities["activityName"] == "Analyse"
    assert task.entities["projectName"] == "Datamigrering"
    assert task.entities["organizationNumber"] == "986191127"


def test_parse_spanish_custom_dimension_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_233727.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER
    assert task.language == "es"
    assert task.entities["dimensionName"] == "Produktlinje"
    assert task.entities["dimensionValues"] == ["Basis", "Standard"]
    assert task.entities["voucherAccount"] == 7100
    assert task.entities["voucherAmount"] == 36400.0
    assert task.entities["voucherDimensionValue"] == "Standard"


def test_parse_german_product_prompt_without_llm():
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / "prompt_20260320_233152.txt"
    task = parse_task_with_gemini(prompt_path.read_text(encoding="utf-8", errors="replace"))
    assert task.task_type == TaskType.CREATE_PRODUCT
    assert task.language == "de"
    assert task.entities["name"] == "Datenberatung"
    assert task.entities["number"] == "5524"
    assert task.entities["priceExcludingVatCurrency"] == 22550.0
    assert task.entities["vatRate"] == 25


@pytest.mark.parametrize(
    ("prompt_file", "expected_task_type"),
    [
        ("prompt_20260320_144908.txt", TaskType.CREATE_EMPLOYEE),
        ("prompt_20260320_145322.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_145435.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_145728.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_145938.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_150330.txt", TaskType.CREATE_CUSTOMER),
        ("prompt_20260320_150850.txt", TaskType.CREATE_SUPPLIER_INVOICE),
        ("prompt_20260320_151442.txt", TaskType.CREATE_EMPLOYEE),
        ("prompt_20260320_152035.txt", TaskType.ISSUE_CREDIT_NOTE),
        ("prompt_20260320_152834.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_155128.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_174007.txt", TaskType.CREATE_SUPPLIER),
        ("prompt_20260320_180716.txt", TaskType.REGISTER_PAYMENT),
        ("prompt_20260320_183641.txt", TaskType.CREATE_EMPLOYEE),
        ("prompt_20260320_193551.txt", TaskType.RUN_PAYROLL),
        ("prompt_20260320_195629.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_201431.txt", TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER),
        ("prompt_20260320_203057.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_210154.txt", TaskType.CREATE_PROJECT),
        ("prompt_20260320_213954.txt", TaskType.CREATE_DEPARTMENT),
        ("prompt_20260320_214648.txt", TaskType.CREATE_DEPARTMENT),
        ("prompt_20260320_214938.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_215011.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_220205.txt", TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER),
        ("prompt_20260320_220228.txt", TaskType.CREATE_PRODUCT),
        ("prompt_20260320_220446.txt", TaskType.CREATE_PROJECT),
        ("prompt_20260320_220503.txt", TaskType.RUN_PAYROLL),
        ("prompt_20260320_220529.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_220749.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_220832.txt", TaskType.REGISTER_PAYMENT),
        ("prompt_20260320_220922.txt", TaskType.CREATE_PROJECT),
        ("prompt_20260320_220957.txt", TaskType.CREATE_SUPPLIER),
        ("prompt_20260320_221218.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_224238.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260320_224419.txt", TaskType.REVERSE_PAYMENT),
        ("prompt_20260320_224421.txt", TaskType.CREATE_EMPLOYEE),
        ("prompt_20260320_224532.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260320_224646.txt", TaskType.REVERSE_PAYMENT),
        ("prompt_20260320_224745.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260320_224815.txt", TaskType.CREATE_PRODUCT),
        ("prompt_20260320_224925.txt", TaskType.REVERSE_PAYMENT),
        ("prompt_20260320_225031.txt", TaskType.CREATE_PROJECT),
        ("prompt_20260320_225032.txt", TaskType.CREATE_EMPLOYEE),
        ("prompt_20260320_225035.txt", TaskType.REVERSE_PAYMENT),
        ("prompt_20260320_225105.txt", TaskType.CREATE_CUSTOMER),
        ("prompt_20260320_225250.txt", TaskType.REGISTER_PAYMENT),
        ("prompt_20260320_225304.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_225321.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_225323.txt", TaskType.CREATE_DEPARTMENT),
        ("prompt_20260320_225332.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_232730.txt", TaskType.RUN_PAYROLL),
        ("prompt_20260320_232739.txt", TaskType.CREATE_SUPPLIER),
        ("prompt_20260320_232749.txt", TaskType.ISSUE_CREDIT_NOTE),
        ("prompt_20260320_232822.txt", TaskType.REVERSE_PAYMENT),
        ("prompt_20260320_232853.txt", TaskType.CREATE_SUPPLIER),
        ("prompt_20260320_233043.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260320_233152.txt", TaskType.CREATE_PRODUCT),
        ("prompt_20260320_233248.txt", TaskType.RUN_PAYROLL),
        ("prompt_20260320_233440.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260320_233447.txt", TaskType.RUN_PAYROLL),
        ("prompt_20260320_233506.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260320_233533.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260320_233727.txt", TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER),
        ("prompt_20260320_233858.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_234043.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260320_234137.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260320_234333.txt", TaskType.RUN_PAYROLL),
        ("prompt_20260320_234547.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260320_234705.txt", TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER),
        ("prompt_20260321_011535.txt", TaskType.REGISTER_PAYMENT),
        ("prompt_20260321_011624.txt", TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER),
        ("prompt_20260321_011754.txt", TaskType.CREATE_DEPARTMENT),
        ("prompt_20260321_011829.txt", TaskType.RUN_PAYROLL),
        ("prompt_20260321_011839.txt", TaskType.REVERSE_PAYMENT),
        ("prompt_20260321_011956.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260321_011957.txt", TaskType.CREATE_DEPARTMENT),
        ("prompt_20260321_012018.txt", TaskType.REGISTER_PAYMENT),
        ("prompt_20260321_012128.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260321_012838.txt", TaskType.REVERSE_PAYMENT),
        ("prompt_20260321_012843.txt", TaskType.RUN_PAYROLL),
        ("prompt_20260321_012844.txt", TaskType.CREATE_EMPLOYEE),
        ("prompt_20260321_012956.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260321_012957.txt", TaskType.CREATE_TRAVEL_EXPENSE),
        ("prompt_20260321_013237.txt", TaskType.ISSUE_CREDIT_NOTE),
        ("prompt_20260321_013238.txt", TaskType.CREATE_DEPARTMENT),
        ("prompt_20260321_013239.txt", TaskType.CREATE_PROJECT_INVOICE),
        ("prompt_20260321_023020.txt", TaskType.REVERSE_PAYMENT),
        ("prompt_20260321_023022.txt", TaskType.CREATE_DEPARTMENT),
        ("prompt_20260321_023106.txt", TaskType.CREATE_SUPPLIER_INVOICE),
        ("prompt_20260321_023834.txt", TaskType.CREATE_INVOICE),
        ("prompt_20260321_023835.txt", TaskType.CREATE_INVOICE),
    ],
)
def test_saved_submission_prompts_are_covered_rule_based(prompt_file: str, expected_task_type: str):
    prompt_path = Path(__file__).resolve().parents[1] / "logs" / "submissions" / prompt_file
    prompt = prompt_path.read_text(encoding="utf-8", errors="replace")
    task = parse_task_rule_based(prompt)
    assert task is not None, prompt_file
    assert task.task_type == expected_task_type


def test_all_saved_submission_payloads_parse_rule_based():
    payloads = sorted((Path(__file__).resolve().parents[1] / "logs" / "submissions").glob("payload_*.json"))
    missing = []
    for payload_path in payloads:
        request = SolveRequest.model_validate(json.loads(payload_path.read_text(encoding="utf-8")))
        task = parse_task_rule_based(request.prompt, file_text=parse_attachments(request.files))
        if task is None:
            missing.append(payload_path.name)
    assert missing == []


def test_parse_offer_letter_payload_routes_to_employee():
    task = _task_from_payload("20260321_132254")
    assert task.task_type == TaskType.CREATE_EMPLOYEE
    assert task.entities["firstName"] == "Catarina"
    assert task.entities["lastName"] == "Oliveira"
    assert task.entities["departmentName"] == "Økonomi"
    assert task.entities["dateOfBirth"] == "1990-02-26"
    assert task.entities["startDate"] == "2026-06-26"
    assert task.entities["annualSalary"] == 610000.0
    assert task.entities["hoursPerDay"] == 7.5


def test_parse_month_end_close_prompt_without_misrouting():
    task = _task_from_payload("20260321_132224")
    assert task.task_type == TaskType.MONTH_END_CLOSE
    assert task.entities["year"] == 2026
    assert task.entities["month"] == 3
    assert task.entities["regularizationAmount"] == 5650.0
    assert task.entities["depreciationCost"] == 80050.0
    assert task.entities["salaryExpenseAccount"] == 5000
    assert task.entities["salaryPayableAccount"] == 2900


def test_parse_receipt_payload_routes_to_receipt_expense():
    task = _task_from_payload("20260321_132238")
    assert task.task_type == TaskType.REGISTER_RECEIPT_EXPENSE
    assert task.entities["itemName"] == "USB-hub"
    assert task.entities["departmentName"] == "Lager"
    assert task.entities["amountInclVat"] == 14550.0
    assert task.entities["vatAmount"] == 2910.0
    assert task.entities["receiptDate"] == "2026-02-17"


def test_parse_overdue_invoice_prompt_routes_to_reminder_workflow():
    task = _task_from_payload("20260321_131108")
    assert task.task_type == TaskType.PROCESS_OVERDUE_INVOICE
    assert task.entities["reminderChargeAmount"] == 65.0
    assert task.entities["partialPaymentAmount"] == 5000.0


def test_parse_norwegian_overdue_invoice_prompt_routes_to_reminder_workflow():
    task = _task_from_payload("20260322_005858")
    assert task.task_type == TaskType.PROCESS_OVERDUE_INVOICE
    assert task.entities["reminderChargeAmount"] == 55.0
    assert task.entities["partialPaymentAmount"] == 5000.0


def test_parse_nynorsk_overdue_invoice_prompt_routes_to_reminder_workflow():
    task = _task_from_payload("20260322_005857")
    assert task.task_type == TaskType.PROCESS_OVERDUE_INVOICE
    assert task.entities["reminderChargeAmount"] == 65.0
    assert task.entities["partialPaymentAmount"] == 5000.0


def test_parse_project_lifecycle_prompt_routes_to_dedicated_workflow():
    task = _task_from_payload("20260321_133039")
    assert task.task_type == TaskType.PROJECT_LIFECYCLE
    assert task.entities["projectName"] == "Migración Cloud Montaña"
    assert task.entities["organizationNumber"] == "903805021"
    assert task.entities["budgetAmount"] == 219800.0
    assert task.entities["managerEmail"] == "ana.rodriguez@example.org"
    assert task.entities["supplierName"] == "Luna SL"
    assert task.entities["supplierCostAmount"] == 46050.0
    assert len(task.entities["hoursEntries"]) == 2


def test_parse_french_project_lifecycle_prompt_routes_without_supplier_misfire():
    task = _task_from_payload("20260321_201559")
    assert task.task_type == TaskType.PROJECT_LIFECYCLE
    assert task.entities["projectName"] == "Migration Cloud Prairie"
    assert task.entities["managerName"] == "Léa Moreau"
    assert task.entities["supplierName"] == "foret sarl"
    assert task.entities["supplierCostAmount"] == 51600.0


def test_parse_portuguese_project_lifecycle_prompt_routes_without_invoice_misfire():
    task = _task_from_payload("20260322_020102")
    assert task.task_type == TaskType.PROJECT_LIFECYCLE
    assert task.entities["projectName"] == "Portal Digital Luz"
    assert task.entities["budgetAmount"] == 220650.0
    assert task.entities["managerEmail"] == "andre.oliveira@example.org"
    assert task.entities["supplierName"] == "Estrela Lda"
    assert task.entities["supplierCostAmount"] == 57350.0


def test_parse_german_project_lifecycle_prompt_routes_without_invoice_misfire():
    task = _task_from_payload("20260322_020139")
    assert task.task_type == TaskType.PROJECT_LIFECYCLE
    assert task.entities["projectName"] == "Cloud-Migration Bergwerk"
    assert task.entities["budgetAmount"] == 249400.0
    assert task.entities["managerEmail"] == "leonie.schneider@example.org"
    assert task.entities["supplierName"] == "Nordlicht GmbH"
    assert task.entities["supplierCostAmount"] == 38900.0


def test_parse_norwegian_reverse_payment_prompt_routes_without_invoice_misfire():
    task = _task_from_payload("20260321_132510")
    assert task.task_type == TaskType.REVERSE_PAYMENT
    assert task.entities["organizationNumber"] == "913083458"
    assert task.entities["amount"] == 21450.0
    assert task.entities["description"] == "Analyserapport"


def test_parse_month_end_close_extracts_requested_depreciation_account():
    task = _task_from_payload("20260321_133309")
    assert task.task_type == TaskType.MONTH_END_CLOSE
    assert task.entities["depreciationExpenseAccount"] == 6030
    assert task.entities["prepaidAccount"] == 1710


def test_parse_ledger_error_prompt_keeps_clause_specific_accounts():
    task = _task_from_payload("20260321_133046")
    assert task.task_type == TaskType.CORRECT_LEDGER_ERRORS
    assert task.entities["wrongAccountCorrection"] == {
        "wrongAccount": 6860,
        "correctAccount": 6590,
        "amount": 2200.0,
    }
    assert task.entities["duplicateVoucher"] == {"account": 6540, "amount": 2200.0}
    assert task.entities["missingVatCorrection"] == {
        "account": 6590,
        "baseAmount": 19900.0,
        "vatAccount": 2710,
        "vatRate": 25.0,
    }


def test_parse_norwegian_ledger_error_prompt_routes_without_llm():
    task = _task_from_payload("20260321_201435")
    assert task.task_type == TaskType.CORRECT_LEDGER_ERRORS
    assert task.entities["wrongAccountCorrection"] == {
        "wrongAccount": 7140,
        "correctAccount": 7100,
        "amount": 5850.0,
    }
    assert task.entities["duplicateVoucher"] == {"account": 7300, "amount": 1200.0}
    assert task.entities["wrongAmountCorrection"] == {
        "account": 7100,
        "wrongAmount": 19050.0,
        "correctAmount": 7100.0,
    }


def test_parse_portuguese_ledger_error_prompt_routes_without_llm():
    task = _task_from_payload("20260321_150952")
    assert task.task_type == TaskType.CORRECT_LEDGER_ERRORS
    assert task.entities["wrongAccountCorrection"] == {
        "wrongAccount": 7300,
        "correctAccount": 7000,
        "amount": 7800.0,
    }
    assert task.entities["duplicateVoucher"] == {"account": 6860, "amount": 3500.0}
    assert task.entities["wrongAmountCorrection"] == {
        "account": 7300,
        "wrongAmount": 15000.0,
        "correctAmount": 10050.0,
    }


def test_parse_year_end_closing_prompt_extracts_assets_and_prepaid_amount():
    task = _task_from_payload("20260321_151019")
    assert task.task_type == TaskType.YEAR_END_CLOSE
    assert len(task.entities["assets"]) == 3
    assert task.entities["assets"][0]["assetAccount"] == 1210
    assert task.entities["prepaidAmount"] == 20350.0
    assert task.entities["taxExpenseAccount"] == 8700
    assert task.entities["taxLiabilityAccount"] == 2920


def test_parse_nynorsk_year_end_closing_prompt_routes_without_llm():
    task = _task_from_payload("20260321_201711")
    assert task.task_type == TaskType.YEAR_END_CLOSE
    assert len(task.entities["assets"]) == 3
    assert task.entities["assets"][2]["assetAccount"] == 1230
    assert task.entities["prepaidAmount"] == 30500.0


def test_parse_french_year_end_close_prompt_routes_without_llm():
    task = _task_from_payload("20260322_013033")
    assert task.task_type == TaskType.YEAR_END_CLOSE
    assert task.language == "fr"
    assert len(task.entities["assets"]) == 3
    assert task.entities["assets"][0]["assetAccount"] == 1240
    assert task.entities["prepaidAmount"] == 23750.0
    assert task.entities["taxExpenseAccount"] == 8700
    assert task.entities["taxLiabilityAccount"] == 2920


def test_parse_french_ledger_growth_prompt_routes_without_llm():
    task = parse_task_rule_based(
        "Les coûts totaux ont augmenté de manière significative de janvier à février 2026. "
        "Analysez le grand livre et identifiez les trois comptes de charges avec la plus forte augmentation. "
        "Créez un projet interne pour chacun des trois comptes avec le nom du compte. "
        "Créez également une activité pour chaque projet."
    )
    assert task is not None
    assert task.task_type == TaskType.ANALYZE_LEDGER_GROWTH
    assert task.entities["year"] == 2026
    assert task.entities["monthFrom"] == 1
    assert task.entities["monthTo"] == 2


def test_parse_french_overdue_invoice_prompt_routes_to_reminder_workflow():
    task = _task_from_payload("20260321_151128")
    assert task.task_type == TaskType.PROCESS_OVERDUE_INVOICE
    assert task.entities["reminderChargeAmount"] == 70.0
    assert task.entities["partialPaymentAmount"] == 5000.0


def test_parse_portuguese_dimension_prompt_routes_without_llm():
    task = _task_from_payload("20260321_151240")
    assert task.task_type == TaskType.CREATE_CUSTOM_DIMENSION_VOUCHER
    assert task.entities["dimensionName"] == "Marked"
    assert task.entities["dimensionValues"] == ["Bedrift", "Privat"]
    assert task.entities["voucherDimensionValue"] == "Bedrift"


def test_parse_spanish_bank_reconciliation_prompt_routes_without_llm():
    task = _task_from_payload("20260321_151442")
    assert task.task_type == TaskType.RECONCILE_BANK_STATEMENT


def test_parse_spanish_growth_prompt_routes_to_growth_workflow():
    task = _task_from_payload("20260321_151043")
    assert task.task_type == TaskType.ANALYZE_LEDGER_GROWTH
    assert task.entities == {"year": 2026, "monthFrom": 1, "monthTo": 2}


def test_parse_employee_contract_payload_extracts_name_and_department():
    task = _task_from_payload("20260321_151012")
    assert task.task_type == TaskType.CREATE_EMPLOYEE
    assert task.entities["firstName"] == "Carmen"
    assert task.entities["lastName"] == "Pérez"
    assert task.entities["departmentName"] == "Regnskap"


def test_parse_portuguese_employee_contract_payload_extracts_name_and_department():
    task = _task_from_payload("20260321_151222")
    assert task.task_type == TaskType.CREATE_EMPLOYEE
    assert task.entities["firstName"] == "Beatriz"
    assert task.entities["lastName"] == "Martins"
    assert task.entities["departmentName"] == "Innkjøp"
