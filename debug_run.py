import json
import asyncio
from app.models import SolveRequest, TripletexCredentials
from app.planning.router import process_task

def run():
    print("Starting debug run...")
    with open("logs/submissions/payload_20260320_174007.json", "r", encoding="utf-8") as f:
        payload = json.load(f)
        
    print(f"Prompt: {payload['prompt']}")
    req = SolveRequest(**payload)
    res = process_task(req)
    print("Result:", res)

if __name__ == "__main__":
    run()
