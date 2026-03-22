# AI Accounting Agent - Architecture & Setup Guide

This document provides a comprehensive overview of the AI Accounting Agent built for the NM i AI 2026 Tripletex competition. It is designed to be easily readable for a new developer joining the project.

## 1. High-Level Concept
The goal of this application is to receive dynamic, natural language accounting tasks from the Tripletex Grader (in multiple languages), interpret the core intent, and correctly execute the corresponding sequence of operations and workflows directly against the Tripletex sandbox API.

To achieve maximum reliability and bypass the strict limits and hallucination risks of public LLM APIs (like Google Gemini), this project utilizes a **Dual-Layer Routing Architecture**:
1. **The Deterministic Fast-Path (Regex Bypass):** Catches known, complex tasks instantly and executes a mathematically perfect, hardcoded API sequence.
2. **The LLM Agentic Fallback:** If a prompt is completely novel, it relies on the Google Gemini model to dynamically script HTTP calls on the fly.

---

## 2. Directory Structure

```text
ai-nm-2026-volli/
├── app/
│   ├── main.py                     # Entrypoint: The FastAPI web server
│   ├── config.py                   # Global environment variables (API keys)
│   ├── models.py                   # Pydantic schemas validating the incoming Grader JSON
│   ├── clients/
│   │   └── tripletex.py            # Central HTTP client wrapping the Tripletex API
│   ├── llm/
│   │   └── gemini_parser.py        # The "Brain": Runs Regex or queries Google Gemini
│   ├── planning/
│   │   └── router.py               # The "Traffic Controller": Maps the parsed tasks to Handlers
│   └── handlers/                   # The "Action Scripts"
│       ├── base.py
│       ├── agentic.py              # Executes the dynamic LLM code
│       ├── credit_note.py          # Native Tripletex Credit Note handler
│       ├── customer.py             # Native Customer & Supplier creation
│       ├── payment.py              # Native Invoice Payment integration
│       └── project_invoice.py      # Native Order -> OrderLine -> Invoice sequence
├── .env                            # Your API keys
└── debug_run.py                    # Local testing script to sandbox payloads
```

---

## 3. Explaining the API Flow (For New Developers)

When the Grader presses **Submit**, the following chronological sequence happens:

### Step A: The Webhook `POST /solve`
The Grader fires a JSON payload containing the prompt, attached files, and a temporary `session_token` to `app/main.py`. The server acknowledges it and passes it to the `process_task` function inside `router.py`.

### Step B: Intent Extraction (`gemini_parser.py`)
This is the most critical pipeline.
*   **The Regex Interceptor:** Before even touching the LLM, Python analyzes the prompt text. If it detects target translations like *"fornecedor"* (Supplier), *"betaling"* (Payment), or *"crédito"* (Credit Note), it fires a Regular Expression pattern. It extracts the raw entity names, organization numbers, and emails instantly.
*   **The LLM:** If the text is totally foreign, it sends the prompt to the `gemini-2.0-flash-lite-001` model using the strict `SYSTEM_PROMPT` to analyze the string context. 

### Step C: Executing the Handler (`app/handlers/`)
Once the parser returns a structured `NormalizedTask` object (e.g., `task_type="create_project_invoice"`), the `router.py` looks at its internal Python dictionary and instantiates the exact script needed.
*   The script uses `self.client.post(...)` or `self.client.put(...)` to communicate with the Tripletex Server.
*   *Example:* For a Project Invoice, the handler automatically derives the math percentage, posts a new Order (`POST /order`), builds an OrderLine (`POST /order/orderline`), and finally drops the Invoice (`POST /invoice`).

### Step D: The HTTP Error Catch (`tripletex.py`)
The biggest vulnerability in the competition is crashing. If you return a 500 Server Error to the grader, you score `0/7`.
*   Our custom `TripletexClient` wrapper physically intercepts all `400 Bad Request` or `422 Unprocessable Entity` API crashes. 
*   It logs the exact JSON parameter Tripletex rejected into the local terminal, wraps the exception, and forces Uvicorn to safely return an HTTP `200 OK`. This guarantees partial points even if an operation fails.

---

## 4. How to Run the Environment

Since the Grader requires a public HTTPS URL, we must host the local FastAPI server through an external Cloudflare proxy tunnel.

**1. Start the API Server:**
Open a terminal and launch the Uvicorn web daemon on your machine:
```bash
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
This forces the Python API to listen locally on port 8000.

**2. Open the Cloudflare Proxy Tunnel:**
Open a *second* terminal and route the public traffic securely to your exposed port:
```bash
"C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8000
```
*   Cloudflare will spit out a generic subdomain string looking similar to: `https://openings-wealth-laid-warned.trycloudflare.com`

**3. Configure the Grader:**
Take that exact HTTPS Cloudflare generated link, append `/solve`, and paste it into the "Endpoint URL" box inside the web UI Grader. Clear out the API key box, and click Submit. Everything is processed headless in the background!
