from app.clients.tripletex import TripletexClient


class _DummyResponse:
    status_code = 201
    content = b'{"value":{"id":1}}'
    text = '{"value":{"id":1}}'

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"value": {"id": 1}}


class _RecordingSession:
    def __init__(self):
        self.calls: list[tuple[str, str, dict]] = []

    def request(self, method: str, url: str, auth=None, **kwargs):
        self.calls.append((method, url, kwargs))
        return _DummyResponse()


def test_tripletex_client_normalizes_manual_voucher_postings_for_tripletex():
    client = TripletexClient("https://example.test/v2", "session-token")
    recording_session = _RecordingSession()
    client.session = recording_session

    original_payload = {
        "date": "2026-01-05",
        "description": "Receipt expense - Tastatur",
        "postings": [
            {
                "date": "2026-01-05",
                "description": "Tastatur",
                "account": {"id": 6550, "number": 6550, "name": "Datautstyr"},
                "department": {"id": 44, "name": "Lager"},
                "amount": 9080.0,
            },
            {
                "date": "2026-01-05",
                "description": "VAT",
                "account": {"id": 2710, "number": 2710, "name": "Input VAT"},
                "amount": 2270.0,
            },
            {
                "date": "2026-01-05",
                "description": "Bank",
                "account": {"id": 1920, "number": 1920, "name": "Bank"},
                "amount": -11350.0,
            },
        ],
    }

    client.post("ledger/voucher", json=original_payload)

    sent_payload = recording_session.calls[0][2]["json"]
    assert [posting["row"] for posting in sent_payload["postings"]] == [1, 2, 3]
    assert [posting["amountGross"] for posting in sent_payload["postings"]] == [9080.0, 2270.0, -11350.0]
    assert [posting["amountGrossCurrency"] for posting in sent_payload["postings"]] == [9080.0, 2270.0, -11350.0]
    assert sent_payload["postings"][0]["account"] == {"id": 6550}
    assert sent_payload["postings"][0]["department"] == {"id": 44}
    assert sent_payload["postings"][1]["account"] == {"id": 2710}
    assert sent_payload["postings"][2]["account"] == {"id": 1920}
    assert all("amount" in posting for posting in sent_payload["postings"])
    assert all("amountGross" not in posting for posting in original_payload["postings"])
