from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import time
import os
import json
from datetime import datetime

from app.models import SolveRequest, SolveResponse
from app.logging_utils import setup_logging, get_logger
from app.planning.router import process_task

setup_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="NM i AI 2026 - Tripletex Agent",
    description="Agentic accounting tasks solver",
    version="1.0.0"
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    logger.info("request_completed", 
                method=request.method, 
                url=str(request.url),
                status_code=response.status_code,
                process_time_ms=round(process_time * 1000, 2))
    return response

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("unhandled_exception", 
                 error=str(exc), 
                 url=str(request.url),
                 exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": "Internal server error"}
    )

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/solve", response_model=SolveResponse)
def solve_task(payload: SolveRequest):
    """
    Main competition endpoint.
    Expects prompt, optional files, and Tripletex credentials.
    Returns {"status": "completed"}
    """
    logger.info("solve_started", 
                prompt=payload.prompt, 
                file_count=len(payload.files))
                
    # Save a permanent copy to logs directory
    os.makedirs("logs/submissions", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with open(f"logs/submissions/prompt_{timestamp}.txt", "w", encoding="utf-8") as f:
        f.write(payload.prompt)
        
    with open(f"logs/submissions/payload_{timestamp}.json", "w", encoding="utf-8") as f:
        f.write(payload.model_dump_json(indent=2))
                
    # Save the prompt to a file so we NEVER lose it
    with open("latest_failed_prompt.txt", "w", encoding="utf-8") as f:
        f.write(payload.prompt)
    
    try:
        result = process_task(payload)
        results = result.get("results", []) if isinstance(result, dict) else []
        failed_results = [
            item for item in results if str(item.get("status", "")).lower() not in {"success", "completed"}
        ]
        if failed_results:
            logger.warning("solve_completed_with_handler_failures", failed_results=failed_results)
        else:
            logger.info("solve_completed_successfully")
    except Exception as e:
        logger.error("solve_failed", error=str(e), exc_info=True)
    return SolveResponse(status="completed")
