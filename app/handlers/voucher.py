from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)

class VoucherHandler(BaseHandler):
    def execute(self) -> dict:
        date = self.entities.get("date", "")
        description = self.entities.get("description", "Bilag")
        
        payload = {
            "date": date,
            "description": description,
            "postings": []
        }
        
        res = self.client.post("ledger/voucher", json=payload)
        return {"status": "success", "id": res['value']['id']}
