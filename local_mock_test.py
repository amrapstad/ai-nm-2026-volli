import sys
import json
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app
from app.planning.task_schema import NormalizedTask, TaskType

client = TestClient(app)

def mock_gemini_parse(prompt, file_text=""):
    print(f"[MOCK] Gemini analyzing prompt: '{prompt}'")
    return NormalizedTask(
        task_type=TaskType.CREATE_EMPLOYEE,
        language="no",
        entities={
            "firstName": "Ola",
            "lastName": "Nordmann",
            "email": "ola@example.org",
            "userType": "ADMIN"
        },
        actions=["Opprett ansatt"],
        confidence=0.98,
        raw_reasoning_summary="User wants to create an employee named Ola Nordmann with admin privileges."
    )

def mock_tripletex_request(self, method, url, **kwargs):
    print(f"[MOCK] Tripletex API call: {method} {url}")
    if "json" in kwargs:
        print(f"[MOCK] Payload: {json.dumps(kwargs['json'], indent=2)}")
    elif "params" in kwargs:
        print(f"[MOCK] Params: {kwargs['params']}")
        
    class MockResponse:
        status_code = 200
        content = b'{"value": {"id": 9999}}'
        
        def json(self):
            return {"value": {"id": 9999}}
            
        def raise_for_status(self):
            pass
            
    return MockResponse()

if __name__ == "__main__":
    print("\n" + "="*50)
    print(" NM i AI 2026 - Local End-to-End Mock Test ")
    print("="*50)
    
    print("\n>>> 1. Testing GET /health")
    res = client.get("/health")
    print(f"Status: {res.status_code}")
    print(f"Body:   {res.json()}")
    
    print("\n>>> 2. Testing POST /solve (Employee Creation)")
    payload = {
        "prompt": "Opprett en ansatt med navn Ola Nordmann, ola@example.org.",
        "tripletex_credentials": {
            "base_url": "https://api.tripletex.io/v2",
            "session_token": "mock_test_token"
        }
    }
    
    with patch("app.planning.router.parse_task_with_gemini", side_effect=mock_gemini_parse):
        with patch("requests.Session.request", autospec=True, side_effect=mock_tripletex_request):
            res = client.post("/solve", json=payload)
            
    print(f"\nFinal Response Status: {res.status_code}")
    print(f"Final Response Body:   {res.json()}")
    print("\n" + "="*50)
    print(" Test finished successfully! ")
    print("="*50 + "\n")
