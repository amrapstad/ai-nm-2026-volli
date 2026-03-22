"""
Live sandbox smoke test.

Required:
    TRIPLETEX_SANDBOX_TOKEN

Optional:
    TRIPLETEX_SANDBOX_BASE_URL
"""

import json
import os

import requests


SANDBOX_BASE_URL = os.getenv("TRIPLETEX_SANDBOX_BASE_URL", "https://kkpqfuj-amager.tripletex.dev/v2")
SANDBOX_TOKEN = os.getenv("TRIPLETEX_SANDBOX_TOKEN")

if not SANDBOX_TOKEN:
    raise SystemExit("Set TRIPLETEX_SANDBOX_TOKEN before running sandbox_test.py.")

AUTH = ("0", SANDBOX_TOKEN)


def section(title: str) -> None:
    print(f"\n{'=' * 55}")
    print(f"  {title}")
    print(f"{'=' * 55}")


def check(label: str, condition: bool, detail: str = "") -> None:
    icon = "[OK]  " if condition else "[FAIL]"
    print(f"  {icon}  {label}" + (f" -- {detail}" if detail else ""))


section("TEST 1: Basic connectivity - list employees")
r = requests.get(
    f"{SANDBOX_BASE_URL}/employee",
    auth=AUTH,
    params={"fields": "id,firstName,lastName,email", "count": 5},
)
print(f"  Status: {r.status_code}")
if r.status_code == 200:
    employees = r.json().get("values", [])
    print(f"  Existing employees: {len(employees)}")
    for employee in employees:
        print(
            "    - "
            f"{employee.get('firstName')} "
            f"{employee.get('lastName')} "
            f"({employee.get('email')})"
        )
    check("Connected to sandbox", True)
else:
    check("Connected to sandbox", False, r.text[:200])

section("TEST 2: Create employee (no userType)")
payload = {
    "firstName": "Test",
    "lastName": "Sandmansen2",
    "email": "test.sandmansen2@example.com",
}
r = requests.post(f"{SANDBOX_BASE_URL}/employee", auth=AUTH, json=payload)
print(f"  Status: {r.status_code}")
print(f"  Response: {json.dumps(r.json(), indent=2)[:500]}")
if r.status_code in (200, 201):
    employee_id = r.json().get("value", {}).get("id")
    check("Employee created", employee_id is not None, f"id={employee_id}")
else:
    check("Employee created", False, r.text[:200])
    employee_id = None

if employee_id:
    section(f"TEST 2b: Set userType ADMINISTRATOR via PUT /employee/{employee_id}")
    r_get = requests.get(
        f"{SANDBOX_BASE_URL}/employee/{employee_id}",
        auth=AUTH,
        params={"fields": "id,firstName,lastName,email,userType"},
    )
    print(f"  GET Status: {r_get.status_code}")
    emp_current = r_get.json().get("value", {})
    print(f"  Current userType: {emp_current.get('userType')}")
    print(f"  Current version: {emp_current.get('version')}")

    put_payload = {**emp_current}
    put_payload.pop("url", None)
    print("  Trying PUT with ADMINISTRATOR string...")
    r_put = requests.put(
        f"{SANDBOX_BASE_URL}/employee/{employee_id}",
        auth=AUTH,
        json={**put_payload, "userType": "ADMINISTRATOR"},
    )
    print(f"  PUT Status: {r_put.status_code}")
    print(f"  PUT Result: {json.dumps(r_put.json(), indent=2)[:400]}")

section("TEST 4: Check userType/roles path")
r3 = requests.get(
    f"{SANDBOX_BASE_URL}/employee",
    auth=AUTH,
    params={"fields": "id,firstName,lastName,email,userType", "count": 3},
)
print(f"  Status: {r3.status_code}")
print(f"  Response:\n{json.dumps(r3.json(), indent=2)[:600]}")

section("TEST 5: Create customer")
cust_payload = {
    "name": "Test Kunde AS",
    "email": "test@testkundeas.no",
    "isCustomer": True,
}
r = requests.post(f"{SANDBOX_BASE_URL}/customer", auth=AUTH, json=cust_payload)
print(f"  Status: {r.status_code}")
print(f"  Response: {json.dumps(r.json(), indent=2)[:400]}")
if r.status_code in (200, 201):
    cust_id = r.json().get("value", {}).get("id")
    check("Customer created", cust_id is not None, f"id={cust_id}")
else:
    check("Customer created", False, r.text[:200])

section("TEST 6: Inspect userType field support in POST /employee")
admin_payload = {
    "firstName": "Admin",
    "lastName": "Testersen",
    "email": "admin.testersen@example.com",
    "userType": "ADMINISTRATOR",
}
r = requests.post(f"{SANDBOX_BASE_URL}/employee", auth=AUTH, json=admin_payload)
print(f"  Status: {r.status_code}")
print(f"  Response: {json.dumps(r.json(), indent=2)[:600]}")
if r.status_code in (200, 201):
    emp_data = r.json().get("value", {})
    check("Admin employee created", emp_data.get("id") is not None, f"id={emp_data.get('id')}")
    check(
        "userType preserved",
        emp_data.get("userType") == "ADMINISTRATOR",
        f"got: {emp_data.get('userType')}",
    )
else:
    check("Admin employee created", False, r.text[:300])

print(f"\n{'=' * 55}")
print("  Sandbox test complete!")
print(f"{'=' * 55}\n")
