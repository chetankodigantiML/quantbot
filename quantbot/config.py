from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

UNIVERSE: list[str] = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AVGO", "ORCL", "CRM", "ADBE", "CSCO", "AMD", "INTC", "NFLX",
    "JPM", "BAC", "WFC", "GS", "MS", "V", "MA", "BRK.B",
    "UNH", "JNJ", "LLY", "PFE", "MRK", "ABBV", "TMO",
    "WMT", "COST", "PG", "KO", "PEP", "HD", "MCD", "NKE", "TSLA",
    "XOM", "CVX", "CAT", "HON", "UNP", "GE",
]
MARKET_TICKER = "SPY"


@dataclass
class Settings:
    start_date: str = "2015-01-01"
    horizon: int = 5
    target: str = "excess"
    up_threshold: float = 0.0
    train_frac: float = 0.70
    val_frac: float = 0.15
    signal_coverage: float = 0.20
    min_pred_return: float = 0.0
    n_seeds: int = 5
    top_k: int = 5
    cost_bps: float = 5.0
    position_dollars: float = 2_000.0
    allow_shorts: bool = False
    sentiment_weight: float = 0.5
    min_sentiment: float = -0.2
    alpaca_feed: str = field(default_factory=lambda: os.getenv("ALPACA_DATA_FEED", "sip"))
    llm_url: str = field(default_factory=lambda: os.getenv("LLM_URL", "http://localhost:11434/v1/chat/completions"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen3.8:27b"))
    llm_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "300")))
    seed: int = 42


SETTINGS = Settings()


def alpaca_keys() -> tuple[str | None, str | None]:
    return os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
