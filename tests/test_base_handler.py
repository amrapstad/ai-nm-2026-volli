from app.handlers.base import BaseHandler
from app.planning.task_schema import NormalizedTask, TaskType


class DummyClient:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def find_first(self, endpoint: str, params: dict | None = None):
        self.calls.append((endpoint, params or {}))
        return {"id": 123}


class DummyHandler(BaseHandler):
    def execute(self) -> dict:
        return {}


def _task() -> NormalizedTask:
    return NormalizedTask(
        task_type=TaskType.CREATE_INVOICE,
        language="en",
        entities={},
        actions=[],
        confidence=1.0,
        raw_reasoning_summary="test",
    )


def test_find_product_uses_openapi_valid_fields():
    client = DummyClient()
    handler = DummyHandler(client, _task())

    product = handler.find_product(product_number="5517")

    assert product == {"id": 123}
    assert client.calls == [
        (
            "product",
            {
                "productNumber": "5517",
                "fields": "id,number,name",
            },
        )
    ]
