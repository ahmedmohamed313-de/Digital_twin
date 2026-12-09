import os
import pathlib

PROJECT_DIR = pathlib.Path("digital-twin-mvp")
VSCODE_DIR = PROJECT_DIR / ".vscode"

REQUIREMENTS = """fastapi==0.115.0
uvicorn==0.30.6
sqlalchemy==2.0.35
pydantic==2.9.2
"""

LAUNCH_JSON = """{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Run Digital Twin MVP (FastAPI)",
            "type": "debugpy",
            "request": "launch",
            "module": "uvicorn",
            "args": ["main:app", "--reload", "--port", "8000"],
            "jinja": true
        }
    ]
}
"""

def build_folder():
    VSCODE_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_DIR / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    print(f"Project folder prepared at: {PROJECT_DIR.resolve()}")

if __name__ == "__main__":
    build_folder()
