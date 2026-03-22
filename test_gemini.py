import sys
from app.llm.gemini_parser import parse_task_with_gemini

try:
    task = parse_task_with_gemini("Opprett en ansatt heter Testmann test@test.com")
    print(f"SUCCESS! Parsed task type: {task.task_type}")
    print(f"Entities found: {task.entities}")
except Exception as e:
    print(f"ERROR: {str(e)}")
    sys.exit(1)
