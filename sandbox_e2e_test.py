import json
import os
import time

import requests


SANDBOX_TOKEN = os.getenv("TRIPLETEX_SANDBOX_TOKEN")
SANDBOX_BASE_URL = os.getenv("TRIPLETEX_SANDBOX_BASE_URL", "https://kkpqfuj-amager.tripletex.dev/v2")
APP_BASE_URL = os.getenv("LOCAL_APP_BASE_URL", "http://127.0.0.1:8000")

if not SANDBOX_TOKEN:
    raise SystemExit("Set TRIPLETEX_SANDBOX_TOKEN before running sandbox_e2e_test.py.")

print("==================================================")
print("  E2E Sandbox Test - Hitting local Uvicorn Server ")
print("==================================================")

prompts = [
    "Opprett en ansatt med navn Henrik Sandvik, hs@example.com. Han skal vare kontoadministrator.",
    "Lag en kunde som heter Henrik WebAS, med epost hs@webas.no",
]

for prompt in prompts:
    print(f"\n[TEST] Sending prompt: '{prompt}'")

    payload = {
        "prompt": prompt,
        "files": [],
        "tripletex_credentials": {
            "base_url": SANDBOX_BASE_URL,
            "session_token": SANDBOX_TOKEN,
        },
    }

    start = time.time()
    try:
        response = requests.post(f"{APP_BASE_URL}/solve", json=payload, timeout=30)
        duration_ms = int((time.time() - start) * 1000)

        print(f"  --> Status: {response.status_code} ({duration_ms} ms)")
        print(f"  --> Response: {json.dumps(response.json(), indent=2)}")

        if response.status_code != 200:
            print("  E2E failed!")
        else:
            print("  E2E success! The agent successfully manipulated the sandbox.")

    except requests.exceptions.ConnectionError:
        print(f"  Could not connect to {APP_BASE_URL}. Is Uvicorn running?")

print("\n==================================================")
