from app.planning.api_rules import TASK_API_RULES
from app.planning.openapi_catalog import OpenApiCatalog, validate_task_api_rules


def test_openapi_catalog_loads_tripletex_dump():
    catalog = OpenApiCatalog.from_file("jsontxt.txt")
    assert catalog.has_operation(TASK_API_RULES["create_invoice"].writes[0])
    assert catalog.has_operation(TASK_API_RULES["create_invoice"].writes[1])
    assert catalog.has_operation(TASK_API_RULES["create_invoice"].writes[2])


def test_all_rulebook_operations_exist_in_openapi_dump():
    catalog = OpenApiCatalog.from_file("jsontxt.txt")
    assert validate_task_api_rules(catalog) == []
