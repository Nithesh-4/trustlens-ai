"""Configuration for TrustLens AI backend."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

if os.getenv("VERCEL"):
    DATA_DIR = Path("/tmp/trustlens_data")
else:
    DATA_DIR = BASE_DIR / "data"

try:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    DATA_DIR = Path("/tmp/trustlens_data")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "trustlens.db"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

EDUCATIONAL_DISCLAIMER = (
    "Educational & Research Use Only: TrustLens AI provides simulated paper-portfolio "
    "tools and evidence-based AI research for Indian equities (NSE/BSE). This is not "
    "investment advice, a brokerage service, or a guarantee of future returns."
)
