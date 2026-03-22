# NM i AI 2026 - Tripletex Agent

Production-grade AI accounting agent for the NM i AI 2026 Tripletex competition. This application acts as a bridge between natural-language prompts and the Tripletex API using Google Gemini to parse intents.

## Architecture Summary
1. **API Layer (`app/main.py`)**: FastAPI exposes the required `POST /solve` and `GET /health` endpoints. It handles request validation using Pydantic models.
2. **LLM Parser (`app/llm/gemini_parser.py`)**: Uses Gemini 2.5 to map multilingual user requests and file contents into a strict `NormalizedTask` schema.
3. **Task Planner & Router (`app/planning/...`)**: Refines parsed entities (e.g., date formats, money decimals) and routes the normalized task to the correct handler based on the `task_type`.
4. **Action Handlers (`app/handlers/...`)**: Independent modules for each entity type (Employee, Customer, Invoice, etc.). They execute safe workflows against the Tripletex API using a robust HTTP client.
5. **Tripletex Client (`app/clients/tripletex.py`)**: Handles the HTTP Basic Auth (`"0": session_token`), backoff retries on ephemeral 5xx errors, and generic data fetching/searching.

## Local Development
1. Clone the repository.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Set your Gemini API key in `.env`:
   ```bash
   cp .env.example .env
   # Edit .env and add GEMINI_API_KEY=xxx
   ```
4. Run the server locally:
   ```bash
   uvicorn app.main:app --reload --port 8080
   ```

## Testing Against a Sandbox
1. Spin up the server locally on port 8080.
2. Send a fake test request using `curl` or Postman:
   ```bash
   curl -X POST http://localhost:8080/solve \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "Create employee Ola Nordmann",
       "tripletex_credentials": {
         "base_url": "https://api.tripletex.io/v2",
         "session_token": "YOUR_TEST_TOKEN"
       }
     }'
   ```

## Cloud Run Deployment (GCP)
This project is configured as a stateless container listening on `$PORT` (default 8080).

1. Build and deploy to Google Cloud Run:
   ```bash
   gcloud run deploy ai-nm-agent \
     --source . \
     --region europe-north1 \
     --allow-unauthenticated \
     --timeout 300 \
     --set-env-vars="LOG_LEVEL=INFO" \
     --set-secrets="GEMINI_API_KEY=gemini-api-key:latest"
   ```
   *(Note: Adjust the secret name based on your Secret Manager setup, or omit it if using Vertex AI default credentials.)*
   
2. The deployment command will output an endpoint URL (e.g., `https://ai-nm-agent-xxx.a.run.app`). Submit this URL to the competition platform.

## Implementation Details
### Fully Implemented
- Pydantic models for incoming `SolveRequest`.
- Google Gemini schema extraction and prompt wrapping.
- Routing mechanism (`TaskType` -> Handler).
- Handlers for: `employee`, `customer`, `product`, `project`, `department`, `travel_expense`, `voucher`, and basic `invoice`.
- Tripletex robust client with proper Base Auth mapping.
- Multilingual and date/money normalization helpers.
- Dockerfile and `.env` setup.

### Scaffolded / Partial
- Multi-line complex Vouchers (the current handler only creates the ledger scaffold).
- Advanced PDF parsing (currently assumes text can be mostly extracted natively or the LLM infers from the context). 

## Suggested Next Tasks for Score Improvement
1. **Fuzzy Search Helpers**: Implement local Levenshtein distance matching when fetching entities to prevent duplicate creation if the prompt contains typos.
2. **Comprehensive Invoice Workflow**: Handle advanced product line lookups and quantity extraction.
3. **Idempotency Checks**: Use `verification/postcheck.py` to assert entity states and gracefully handle retries on exact duplicates.
4. **Vision Support**: Hook into `gemini-pro-vision` using base64 images if the competition sends many non-readable PDFs/images instead of text.
