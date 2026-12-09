# TrustLens AI (Single-File Full-Stack)

> **"Don't just trust the prediction. See the evidence behind it."**

**TrustLens AI** is an evidence-first, autonomous AI equity research desk for Indian stock markets (NSE/BSE), packaged into **one single deployable file (`app.py`)** containing both the FastAPI + LangGraph backend and the interactive 7-tab Chart.js frontend.

## Run Locally

```powershell
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000/** in your browser (Swagger API docs at `/docs`).

## Deploy to Vercel / Render

- **Vercel:** Root directory `./` — `vercel.json` routes all requests directly to `app.py`. Add `GEMINI_API_KEY` in Environment Variables (optional; falls back to deterministic evidence synthesis when omitted).
- **Render:** Start command `uvicorn app:app --host 0.0.0.0 --port $PORT`.

## Run Tests

```powershell
pytest test_app.py -v
```
