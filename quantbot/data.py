from __future__ import annotations

import datetime as dt
import hashlib
import logging
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, SETTINGS, alpaca_keys

log = logging.getLogger(__name__)
COLS = ["symbol", "date", "open", "high", "low", "close", "volume"]


def _from_alpaca(symbols: list[str], start: str, end: str | None) -> pd.DataFrame:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    key, secret = alpaca_keys()
    client = StockHistoricalDataClient(key, secret)
    if end is None and SETTINGS.alpaca_feed == "sip":
        end_ts = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16)
    else:
        end_ts = pd.Timestamp(end) if end else None
    frames = []
    for i in range(0, len(symbols), 20):
        req = StockBarsRequest(
            symbol_or_symbols=symbols[i:i + 20],
            timeframe=TimeFrame.Day,
            start=pd.Timestamp(start).to_pydatetime(),
            end=end_ts.to_pydatetime() if end_ts is not None else None,
            adjustment=Adjustment.ALL,
            feed=DataFeed(SETTINGS.alpaca_feed),
        )
        frames.append(client.get_stock_bars(req).df.reset_index())
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return df[COLS]


def _require_keys() -> None:
    key, secret = alpaca_keys()
    if not (key and secret):
        raise SystemExit("Alpaca keys missing: put ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (see .env.example).")


def load_bars(symbols: list[str], start: str | None = None, end: str | None = None,
              use_cache: bool = True) -> pd.DataFrame:
    start = start or SETTINGS.start_date
    sym_hash = hashlib.md5(",".join(sorted(symbols)).encode()).hexdigest()[:8]
    tag = f"alpaca_{start}_{end or dt.date.today().isoformat()}_{sym_hash}"
    cache = Path(DATA_DIR) / f"bars_{tag}.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)

    _require_keys()
    log.info("Downloading %d symbols from Alpaca ...", len(symbols))
    df = _from_alpaca(symbols, start, end)

    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["volume"] >= 0)]
    df = df.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    missing = sorted(set(symbols) - set(df["symbol"]))
    if missing:
        log.warning("No data for: %s", ", ".join(missing))
    df.to_pickle(cache)
    return df
