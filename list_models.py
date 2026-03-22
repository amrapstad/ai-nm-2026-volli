import os
import requests
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
res = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}")
import json
for m in res.json().get("models", []):
    print(m["name"].split("/")[-1])
