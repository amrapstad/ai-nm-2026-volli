import json
import re
from google import genai
from google.genai import types
from app.handlers.base import BaseHandler
from app.logging_utils import get_logger
from app.config import settings

logger = get_logger(__name__)

AGENTIC_SYSTEM_PROMPT = """You are an elite Python developer and Tripletex API expert.
The user will provide a natural language accounting task (in various languages) specifically intended for the Tripletex v2 REST API.

Your objective: Write a highly robust Python function named `solve(client, files=None)` that fulfills the user's request.

The `client` object is an instance of `TripletexClient` and provides these helper methods:
- `client.get(endpoint: str, params: dict = None) -> dict`
- `client.post(endpoint: str, json: dict = None, data: Any = None, files: Any = None, params: dict = None) -> dict`
- `client.put(endpoint: str, json: dict = None, params: dict = None) -> dict`
- `client.delete(endpoint: str, params: dict = None) -> dict`

(Note: Do not include '/v2/' or the base URL in the endpoint string. Just use 'customer', 'invoice', 'ledger/voucher', etc.)

Common Tripletex Endpoints (POST):
/employee, /customer, /project, /department, /product, /invoice, /order, /ledger/voucher, /travelExpense, /documentArchive/...

Requirements:
1. You MUST return ONLY valid Python code. No markdown fences, no explanations, no text before or after the code.
2. Define the function exactly as `def solve(client, files=None):`
3. Always fetch necessary IDs (Customer, Product, Department, Project) using `client.get` before using them.
4. Do not just silently skip things. Make the API calls that match the user's intent.

*** CRITICAL TRIPLETEX API QUIRKS ***
- INVOICES: You cannot pass `invoiceLines` directly to `/invoice`. You MUST FIRST create an Order (`POST /order` with `customer.id`, `orderDate`), THEN create OrderLines (`POST /order/orderline` with `order.id`, `description`, `count` instead of quantity, `unitPriceExcludingVatCurrency`, `vatType.id`), and FINALLY create the Invoice (`POST /invoice` with `invoiceDate` and `orders: [{'id': order_id}]`).
- VAT TYPES (MVA): Use GET `/ledger/vatType` if uncertain, but usually: 25% VAT = id 1, 15% VAT (food) = id 11, 0% VAT = id 5.
- DATES: Use `datetime.date.today().isoformat()` if a date is required but not provided in the prompt.
- BOOLEANS: Tripletex uses standard booleans `true`/`false` in JSON, Python handles this natively with `True`/`False`.
- FILE UPLOADS: If a file attachment is provided in `files` and needed, decode it using `base64.b64decode(files[0].content_base64)` and use the `files` argument in `client.post`. E.g.: `client.post('documentArchive/reception', files={'file': (files[0].filename, base_data, files[0].mime_type)})`.
- ACTION ENDPOINTS: For endpoints like `/invoice/{id}/:payment`, `/invoice/{id}/:send`, or `/invoice/{id}/:createCreditNote`, send required action parameters via `params=...` on `client.put(...)`.
"""

class AgenticHandler(BaseHandler):
    def execute(self) -> dict:
        logger.info("executing_agentic_fallback_handler")
        
        try:
            # We must access the original raw prompt. 
            # In our current setup, we need a way to pass the raw prompt down. 
            # We'll assume self.task.raw_reasoning_summary or we can read latest_failed_prompt.txt for now
            # To be robust, the router should pass the raw prompt. 
            # For this MVP, we will read the payload's prompt if it's stored, 
            # but since handler interface is (client, task), we'll read from task attributes if injected.
            raw_prompt = getattr(self.task, "raw_prompt", "")
            if not raw_prompt:
                # Fallback to reading the file we just saved in main.py
                try:
                    with open("latest_failed_prompt.txt", "r", encoding="utf-8") as f:
                        raw_prompt = f.read()
                except Exception:
                    raw_prompt = self.task.raw_reasoning_summary # LLM's summary
            
            logger.info("agentic_handler_processing_prompt", prompt=raw_prompt)
            
            # Load valid endpoints to ground the LLM
            valid_endpoints = ""
            try:
                with open("post_routes.txt", "r", encoding="utf-8") as f:
                    valid_endpoints = f.read()
            except Exception:
                pass
                
            prompt_with_routes = f"Task: {raw_prompt}\n\nAvailable POST Endpoints:\n{valid_endpoints}\n\n"
            if hasattr(self.task, "files") and self.task.files:
                prompt_with_routes += "Files provided in 'files' argument:\n"
                for f in self.task.files:
                    prompt_with_routes += f"- {f.filename} (Type: {f.mime_type})\n"
                prompt_with_routes += "\n"
            
            # Use Gemini to generate code
            if settings.gemini_api_key:
                genai_client = genai.Client(api_key=settings.gemini_api_key)
            else:
                genai_client = genai.Client()
                
            import time
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = genai_client.models.generate_content(
                        model=settings.gemini_model,
                        contents=[
                            types.Content(role="user", parts=[types.Part.from_text(text=prompt_with_routes)])
                        ],
                        config=types.GenerateContentConfig(
                            system_instruction=AGENTIC_SYSTEM_PROMPT,
                            temperature=0.2, # Low temperature for code generation
                        ),
                    )
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        logger.warning("agentic_rate_limit_encountered", attempt=attempt, error=str(e))
                        time.sleep(65)  # Pause for 65s to outlast 60s rolling TPM windows
                    else:
                        raise ValueError(f"Agentic LLM failure after {max_retries} attempts: {str(e)}")
            
            # Execute the generated code
            generated_code = response.text
            
            # Clean up markdown if the LLM hallucinated it despite instructions
            if "```python" in generated_code:
                generated_code = re.search(r'```python(.*?)```', generated_code, re.DOTALL).group(1)
            elif "```" in generated_code:
                generated_code = re.search(r'```(.*?)```', generated_code, re.DOTALL).group(1)
                
            generated_code = generated_code.strip()
            logger.info("agentic_handler_generated_code", code=generated_code[:200] + "...")
            
            # Save the code to disk for absolute visibility during debugging
            try:
                with open("logs/submissions/last_agentic_code.py", "w", encoding="utf-8") as f:
                    f.write(generated_code)
            except Exception:
                pass
            
            # Compile and execute
            namespace = {}
            exec(generated_code, namespace)
            
            if "solve" in namespace:
                task_files = getattr(self.task, "files", None)
                namespace["solve"](self.client, files=task_files)
                logger.info("agentic_handler_execution_success")
                return {"status": "success", "agentic": True}
            else:
                logger.error("agentic_handler_missing_solve_function")
                return {"status": "failed", "reason": "Generated code missing solve() function"}
                
        except Exception as e:
            logger.error("agentic_handler_failed", error=str(e))
            return {"status": "failed", "reason": str(e)}
