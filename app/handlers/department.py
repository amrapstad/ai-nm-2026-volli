from app.handlers.base import BaseHandler
from app.logging_utils import get_logger

logger = get_logger(__name__)

class DepartmentHandler(BaseHandler):
    def execute(self) -> dict:
        logger.info("executing_department_handler", task_type=self.task.task_type)
        
        payload = {}
        if "name" in self.entities:
            payload["name"] = self.entities["name"]
        if "departmentNumber" in self.entities:
            payload["departmentNumber"] = self.entities["departmentNumber"]
            
        if self.task.task_type == "create_department":
            existing = self.find_department(name=self.entities.get("name"), fields="id,name,departmentNumber")
            if existing:
                return {"status": "success", "department_id": existing["id"], "department_status": "already_exists"}
            resp = self.client.post("department", json=payload)
            department_id = resp.get("value", {}).get("id")
            return {"status": "success", "department_id": department_id}
            
        return {"status": "unhandled_task"}
