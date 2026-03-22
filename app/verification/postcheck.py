from app.clients.tripletex import TripletexClient
from app.logging_utils import get_logger

logger = get_logger(__name__)

def verify_entity_exists(client: TripletexClient, endpoint: str, entity_id: int) -> bool:
    """Verifies that the entity was actually persisted in Tripletex."""
    try:
        res = client.get(f"{endpoint}/{entity_id}")
        if res and res.get("value", {}).get("id") == entity_id:
            logger.info("verification_passed", endpoint=endpoint, id=entity_id)
            return True
        return False
    except Exception as e:
        logger.warning("verification_failed", endpoint=endpoint, id=entity_id, error=str(e))
        return False
