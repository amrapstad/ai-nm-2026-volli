from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)

class CustomerHandler(BaseHandler):
    def _build_payload(self) -> dict:
        payload = {}
        if "name" in self.entities:
            payload["name"] = self.entities["name"]
        if "email" in self.entities:
            payload["email"] = self.entities["email"]
        if "organizationNumber" in self.entities:
            payload["organizationNumber"] = self.entities["organizationNumber"]

        postal_address = self.entities.get("postalAddress")
        if isinstance(postal_address, dict) and postal_address:
            payload["postalAddress"] = postal_address

        return payload

    def _find_existing(self, endpoint: str, name: str | None, organization_number: str | None) -> dict | None:
        if endpoint == "customer":
            return self.find_customer(
                organization_number=organization_number,
                name=name,
                fields="id,name,organizationNumber",
            )
        if endpoint == "supplier":
            return self.find_supplier(
                organization_number=organization_number,
                email=self.entities.get("email"),
                fields="id,name,organizationNumber,email",
            )
        return None

    def execute(self) -> dict:
        logger.info("executing_customer_handler", task_type=self.task.task_type)

        payload = self._build_payload()
        name = payload.get("name")
        organization_number = payload.get("organizationNumber")

        if self.task.task_type == "create_supplier":
            existing = self._find_existing("supplier", name, organization_number)
            if existing:
                logger.info("supplier_already_exists", id=existing["id"])
                return {"status": "success", "supplier_id": existing["id"]}

            resp = self.client.post("supplier", json=payload)
            supplier_id = resp.get("value", {}).get("id")
            return {"status": "success", "supplier_id": supplier_id}

        if self.task.task_type == "create_customer":
            existing = self._find_existing("customer", name, organization_number)
            if existing:
                logger.info("customer_already_exists", id=existing["id"])
                return {"status": "success", "customer_id": existing["id"]}

            payload["isCustomer"] = True
            resp = self.client.post("customer", json=payload)
            customer_id = resp.get("value", {}).get("id")
            return {"status": "success", "customer_id": customer_id}

        elif self.task.task_type == "update_customer":
            existing = self._find_existing("customer", name, organization_number)
            if not existing:
                return {"status": "failed", "reason": "Customer not found"}

            cust_id = existing["id"]
            self.client.put(f"customer/{cust_id}", json=payload)
            return {"status": "success", "customer_id": cust_id}

        return {"status": "unhandled_task"}
