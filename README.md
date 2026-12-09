# Digital Twin Inclusion MVP

## Files
- `main.py` — FastAPI backend
- `index.html` — browser interface
- `requirements.txt` — Python dependencies
- `.vscode/launch.json` — VS Code launch configuration

## Run
1. Open this folder in VS Code.
2. In a terminal, run:
   `python -m venv .venv`
3. Activate the virtual environment.
4. Install dependencies:
   `pip install -r requirements.txt`
5. Run the server:
   `uvicorn main:app --reload --port 8000`
6. Open `http://127.0.0.1:8000`.

Note: `main.py` and `index.html` are prepared as placeholders in this package;
copy the corresponding `MAIN_PY` and `INDEX_HTML` contents from your original
message into those two files before running.
