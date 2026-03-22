import copy
import time
import requests
from requests.auth import HTTPBasicAuth
from typing import Dict, Any, Optional

from app.logging_utils import get_logger

logger = get_logger(__name__)

_LEDGER_VOUCHER_REFERENCE_FIELDS = (
    "account",
    "customer",
    "supplier",
    "employee",
    "project",
    "product",
    "department",
    "vatType",
    "voucherType",
    "asset",
    "freeAccountingDimension1",
    "freeAccountingDimension2",
    "freeAccountingDimension3",
)


def _normalize_reference_payload(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    if value.get("id") is not None:
        return {"id": value["id"]}
    if value.get("number") is not None:
        return {"number": value["number"]}
    return value


def _normalize_ledger_voucher_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    postings = payload.get("postings")
    if not isinstance(postings, list):
        return payload

    normalized_payload = copy.deepcopy(payload)
    if "voucherType" in normalized_payload:
        normalized_payload["voucherType"] = _normalize_reference_payload(normalized_payload["voucherType"])

    for index, posting in enumerate(normalized_payload.get("postings", []), start=1):
        if not isinstance(posting, dict):
            continue
        if int(posting.get("row") or 0) <= 0:
            posting["row"] = index

        amount_gross = posting.get("amountGross")
        if amount_gross is None and posting.get("amount") is not None:
            amount_gross = posting["amount"]
            posting["amountGross"] = amount_gross
        if posting.get("amountGrossCurrency") is None:
            if posting.get("amountCurrency") is not None:
                posting["amountGrossCurrency"] = posting["amountCurrency"]
            elif amount_gross is not None:
                posting["amountGrossCurrency"] = amount_gross

        for field in _LEDGER_VOUCHER_REFERENCE_FIELDS:
            if field in posting:
                posting[field] = _normalize_reference_payload(posting[field])

    return normalized_payload

class TripletexAPIError(Exception):
    def __init__(self, message: str, status_code: int = None, response: dict = None):
        if response:
            message = f"{message} - Details: {response}"
        super().__init__(message)
        self.status_code = status_code
        self.response = response

class TripletexClient:
    def __init__(self, base_url: str, session_token: str):
        self.base_url = base_url.rstrip("/")
        self.auth = HTTPBasicAuth("0", session_token)
        self.session = requests.Session()
        
    def _request(self, method: str, endpoint: str, **kwargs) -> Any:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        
        # Default retries for transient 5xx errors
        max_retries = 3
        backoff_factor = 0.5
        
        for attempt in range(max_retries):
            logger.debug("tripletex_request", method=method, url=url, attempt=attempt+1)
            try:
                response = self.session.request(method, url, auth=self.auth, **kwargs)
                
                # Check for rate limiting or server errors to retry
                if response.status_code in [429, 500, 502, 503, 504] and attempt < max_retries - 1:
                    time.sleep(backoff_factor * (2 ** attempt))
                    continue
                    
                response.raise_for_status()
                
                # Some DELETE endpoints don't return JSON
                if not response.content:
                    return {"status": "success"}
                    
                return response.json()
                
            except requests.exceptions.HTTPError as e:
                resp = e.response
                error_body = {}
                try:
                    error_body = resp.json()
                except Exception:
                    error_body = {"raw": resp.text}
                
                request_json = kwargs.get("json")
                logger.error(
                    "tripletex_http_error",
                    status=resp.status_code,
                    body=error_body,
                    url=url,
                    request_json=request_json,
                )
                raise TripletexAPIError(
                    f"Tripletex API Error {resp.status_code}", 
                    status_code=resp.status_code, 
                    response=error_body
                )
            except requests.exceptions.RequestException as e:
                logger.error("tripletex_connection_error", error=str(e), url=url)
                if attempt == max_retries - 1:
                    raise TripletexAPIError(f"Connection error: {str(e)}")
                time.sleep(backoff_factor * (2 ** attempt))

    def get(self, endpoint: str, params: Optional[Dict] = None) -> Any:
        return self._request("GET", endpoint, params=params)

    def post(
        self,
        endpoint: str,
        json: Optional[Dict] = None,
        data: Any = None,
        files: Any = None,
        params: Optional[Dict] = None,
    ) -> Any:
        if endpoint.strip("/") == "ledger/voucher":
            json = _normalize_ledger_voucher_payload(json)
        return self._request("POST", endpoint, json=json, data=data, files=files, params=params)

    def put(self, endpoint: str, json: Optional[Dict] = None, params: Optional[Dict] = None) -> Any:
        return self._request("PUT", endpoint, json=json, params=params)

    def delete(self, endpoint: str, params: Optional[Dict] = None) -> Any:
        return self._request("DELETE", endpoint, params=params)

    def find_first(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Dict]:
        """Helper to get a single matching item from list endpoints."""
        p = params or {}
        p["count"] = 1
        res = self.get(endpoint, params=p)
        if res and "values" in res and res["values"]:
            return res["values"][0]
        return None
