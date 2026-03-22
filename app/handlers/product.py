from app.handlers.base import BaseHandler
from app.logging_utils import get_logger
from app.planning.api_rules import SALES_VAT_TYPE_BY_RATE

logger = get_logger(__name__)

class ProductHandler(BaseHandler):
    def execute(self) -> dict:
        logger.info("executing_product_handler", task_type=self.task.task_type)
        
        payload = {}
        if "name" in self.entities:
            payload["name"] = self.entities["name"]
        if "number" in self.entities:
            payload["number"] = self.entities["number"]
        if "costExcludingVatCurrency" in self.entities:
            payload["costExcludingVatCurrency"] = float(self.entities["costExcludingVatCurrency"])
        if "priceExcludingVatCurrency" in self.entities:
            payload["priceExcludingVatCurrency"] = float(self.entities["priceExcludingVatCurrency"])
        if "vatRate" in self.entities:
            vat_rate = int(float(self.entities["vatRate"]))
            vat_type_id = SALES_VAT_TYPE_BY_RATE.get(vat_rate)
            if vat_type_id:
                payload["vatType"] = {"id": vat_type_id}

        if self.task.task_type == "create_product":
            resp = self.client.post("product", json=payload)
            product_id = resp.get("value", {}).get("id")
            return {"status": "success", "product_id": product_id}
            
        return {"status": "unhandled_task"}
