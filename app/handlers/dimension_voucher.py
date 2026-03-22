import datetime

from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)


class DimensionVoucherHandler(BaseHandler):
    def _find_dimension_name(self, dimension_name: str) -> dict | None:
        response = self.client.get(
            "ledger/accountingDimensionName",
            params={"fields": "id,dimensionName,dimensionIndex,active", "count": 100},
        )
        for value in response.get("values", []) if response else []:
            if str(value.get("dimensionName", "")).strip().lower() == dimension_name.strip().lower():
                return value
        return None

    def _find_dimension_value(self, dimension_index: int, display_name: str) -> dict | None:
        response = self.client.get(
            "ledger/accountingDimensionValue/search",
            params={"dimensionIndex": dimension_index, "fields": "id,displayName,dimensionIndex", "count": 100},
        )
        for value in response.get("values", []) if response else []:
            if str(value.get("displayName", "")).strip().lower() == display_name.strip().lower():
                return value
        return None

    def execute(self) -> dict:
        logger.info("executing_dimension_voucher_handler", task_type=self.task.task_type)
        entities = self.entities

        dimension_name = entities.get("dimensionName")
        dimension_values = entities.get("dimensionValues", [])
        voucher_account = entities.get("voucherAccount")
        voucher_amount = entities.get("voucherAmount")
        voucher_dimension_value = entities.get("voucherDimensionValue")
        voucher_date = entities.get("date") or datetime.date.today().isoformat()
        voucher_description = entities.get("description") or f"Voucher for dimension {dimension_name}"

        if not dimension_name or not voucher_account or not voucher_amount:
            logger.error("missing_entities_for_dimension_voucher", entities=entities)
            return {"status": "failed", "reason": "Missing required fields"}

        account = self.find_account(number=voucher_account, fields="id,number,name")
        if not account:
            return {"status": "failed", "reason": f"Account {voucher_account} could not be resolved"}
        offset_account = self.find_account(number=1920, fields="id,number,name")
        if not offset_account:
            return {"status": "failed", "reason": "Offset account 1920 could not be resolved"}

        dimension = self._find_dimension_name(dimension_name)
        if not dimension:
            created = self.client.post("ledger/accountingDimensionName", json={"dimensionName": dimension_name})
            dimension = created.get("value", {})
        dimension_id = dimension.get("id")
        dimension_index = dimension.get("dimensionIndex")
        if not dimension_id or not dimension_index:
            return {"status": "failed", "reason": "Could not resolve accounting dimension"}

        logger.info("resolved_dimension_name", id=dimension_id, dimension_index=dimension_index)

        target_value_id = None
        normalized_target = str(voucher_dimension_value or "").strip().lower()
        for value_name in dimension_values:
            existing_value = self._find_dimension_value(dimension_index, value_name)
            if existing_value:
                value_id = existing_value.get("id")
            else:
                created_value = self.client.post(
                    "ledger/accountingDimensionValue",
                    json={
                        "displayName": value_name,
                        "dimensionIndex": dimension_index,
                    },
                )
                value_id = created_value.get("value", {}).get("id")
            if value_id and str(value_name).strip().lower() == normalized_target:
                target_value_id = value_id

        if not target_value_id and voucher_dimension_value:
            target_existing = self._find_dimension_value(dimension_index, voucher_dimension_value)
            if target_existing:
                target_value_id = target_existing.get("id")

        if not target_value_id:
            logger.error("target_dimension_value_not_created", target=voucher_dimension_value)
            return {"status": "failed", "reason": "Target dimension value not created"}

        posting_dimension_field = f"freeAccountingDimension{dimension_index}"
        voucher_payload = {
            "date": voucher_date,
            "description": voucher_description,
            "postings": [
                {
                    "date": voucher_date,
                    "description": voucher_description,
                    "account": {"id": account["id"], "number": int(voucher_account), "name": account["name"]},
                    "amount": float(voucher_amount),
                    posting_dimension_field: {"id": target_value_id},
                },
                {
                    "date": voucher_date,
                    "description": voucher_description,
                    "account": {"id": offset_account["id"], "number": 1920, "name": offset_account["name"]},
                    "amount": -float(voucher_amount),
                },
            ],
        }

        response = self.client.post("ledger/voucher", json=voucher_payload)
        voucher_id = response.get("value", {}).get("id")
        if voucher_id:
            logger.info("created_voucher_with_dimension", voucher_id=voucher_id, dimension_field=posting_dimension_field)
            return {"status": "success", "voucher_id": voucher_id}

        logger.error("failed_to_create_voucher", response=response)
        return {"status": "failed", "reason": "Voucher creation failed"}
