import requests
import json
from requests.auth import HTTPBasicAuth

with open("logs/submissions/payload_20260320_180716.json", "r", encoding="utf-8") as f:
    token = json.load(f)["tripletex_credentials"]["session_token"]

url = "https://tx-proxy-jwanbnu3pq-lz.a.run.app/v2/swagger.json"
resp = requests.get(url, auth=HTTPBasicAuth("0", token))
if resp.status_code == 200:
    data = resp.json()
    paths = data.get("paths", {})
    for path, methods in paths.items():
        if "payment" in path.lower() or "betaling" in path.lower() or "invoice/" in path.lower():
            for method, details in methods.items():
                print(f"[{method.upper()}] {path}")
                params = details.get("parameters", [])
                for p in params:
                    print(f"  - {p['name']} ({p.get('in')}, required={p.get('required', False)})")
                print("---")
else:
    print(f"Failed to fetch swagger: {resp.status_code}")
