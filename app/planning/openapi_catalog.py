import json
from dataclasses import dataclass
from pathlib import Path

from app.planning.api_rules import TASK_API_RULES, ApiOperation


HTTP_METHODS = {"get", "post", "put", "delete", "patch", "options", "head"}


def _extract_json_text(raw_text: str) -> str:
    first_brace = raw_text.find("{")
    if first_brace == -1:
        raise ValueError("Could not locate JSON body in OpenAPI dump")
    return raw_text[first_brace:]


def _normalize_endpoint(endpoint: str) -> str:
    endpoint = endpoint.strip()
    if not endpoint.startswith("/"):
        endpoint = f"/{endpoint}"
    return endpoint


@dataclass(frozen=True)
class OpenApiOperation:
    method: str
    endpoint: str
    summary: str


class OpenApiCatalog:
    def __init__(self, operations: set[tuple[str, str]]):
        self._operations = operations

    @classmethod
    def from_file(cls, path: str | Path = "jsontxt.txt") -> "OpenApiCatalog":
        raw_text = Path(path).read_text(encoding="utf-8", errors="replace")
        spec = json.loads(_extract_json_text(raw_text))
        operations: set[tuple[str, str]] = set()
        for endpoint, methods in spec.get("paths", {}).items():
            normalized_endpoint = _normalize_endpoint(endpoint)
            for method in methods:
                method_lower = method.lower()
                if method_lower in HTTP_METHODS:
                    operations.add((method_lower, normalized_endpoint))
        return cls(operations)

    def has_operation(self, operation: ApiOperation) -> bool:
        return (operation.method.lower(), _normalize_endpoint(operation.endpoint)) in self._operations


def validate_task_api_rules(catalog: OpenApiCatalog) -> list[str]:
    missing: list[str] = []
    for rule in TASK_API_RULES.values():
        for operation in (*rule.lookups, *rule.writes):
            if not catalog.has_operation(operation):
                missing.append(f"{rule.task_type}: {operation.method} {operation.endpoint}")
    return missing
