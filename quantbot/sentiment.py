from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import requests

from .config import SETTINGS, alpaca_keys

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a financial news sentiment rater. You only rate the headlines you are given; "
    "do not use outside knowledge and do not give investment advice. "
    "Respond with a single JSON object and nothing else."
)

USER_TEMPLATE = """Company ticker: {symbol}
Quantitative model view: {direction} over the next {horizon} trading days (P(outperform)={prob:.2f}, expected excess return={pred:+.2%}).

Recent headlines (newest first):
{headlines}

Rate the headlines on these variables, each a number from -1.0 (very negative) to +1.0 (very positive), 0 if not covered:
- "current_sentiment": tone of news about the company's current situation
- "outlook_sentiment": tone of news about the company's future prospects (guidance, products, demand)
- "risk_flag": -1.0 if headlines mention a severe event (fraud, lawsuit, recall, bankruptcy, major downgrade), else 0
- "confidence": 0.0-1.0, how informative the headlines are

Return exactly: {{"current_sentiment": x, "outlook_sentiment": x, "risk_flag": x, "confidence": x, "reason": "<= 20 words"}}"""


@dataclass
class Sentiment:
    score: float
    detail: dict
    available: bool


def fetch_headlines(symbol: str, limit: int = 10) -> list[str]:
    key, secret = alpaca_keys()
    if not (key and secret):
        return []
    try:
        from alpaca.data.historical.news import NewsClient
        from alpaca.data.requests import NewsRequest
        news = NewsClient(key, secret).get_news(NewsRequest(symbols=symbol, limit=limit))
        items = news.data.get("news", []) if hasattr(news, "data") else news.news
        return [f"- {n.created_at:%Y-%m-%d}: {n.headline}" for n in items]
    except Exception as e:
        log.warning("News fetch failed for %s: %s", symbol, e)
        return []


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in LLM reply")
    d = json.loads(m.group(0))
    clip = lambda v: max(-1.0, min(1.0, float(v)))
    return {"current_sentiment": clip(d.get("current_sentiment", 0)),
            "outlook_sentiment": clip(d.get("outlook_sentiment", 0)),
            "risk_flag": clip(d.get("risk_flag", 0)),
            "confidence": max(0.0, min(1.0, float(d.get("confidence", 0)))),
            "reason": str(d.get("reason", ""))[:200]}


def llm_available() -> bool:
    try:
        base = SETTINGS.llm_url.split("/v1/")[0]
        requests.get(base, timeout=2)
        return True
    except requests.RequestException:
        return False


def warm_up(timeout: float = 600.0) -> bool:
    import time
    t0 = time.time()
    try:
        if ":11434" in SETTINGS.llm_url:
            base = SETTINGS.llm_url.split("/v1/")[0]
            r = requests.post(f"{base}/api/generate", timeout=timeout,
                              json={"model": SETTINGS.llm_model, "keep_alive": "30m"})
        else:
            r = requests.post(SETTINGS.llm_url, timeout=timeout, json={
                "model": SETTINGS.llm_model, "max_tokens": 1,
                "messages": [{"role": "user", "content": "ok"}]})
        r.raise_for_status()
    except Exception as e:
        log.warning("LLM warm-up failed (%s) - continuing without sentiment.", e)
        return False
    log.info("LLM %s loaded in %.0fs", SETTINGS.llm_model, time.time() - t0)
    return True


def get_sentiment(symbol: str, prob: float, pred: float, horizon: int) -> Sentiment:
    headlines = fetch_headlines(symbol)
    if not headlines:
        return Sentiment(0.0, {"reason": "no headlines"}, False)
    prompt = USER_TEMPLATE.format(symbol=symbol, direction="outperform" if pred > 0 else "underperform",
                                  horizon=horizon, prob=prob, pred=pred, headlines="\n".join(headlines))
    try:
        r = requests.post(SETTINGS.llm_url, timeout=SETTINGS.llm_timeout, json={
            "model": SETTINGS.llm_model, "temperature": 0,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        })
        r.raise_for_status()
        d = _parse(r.json()["choices"][0]["message"]["content"])
    except Exception as e:
        log.warning("LLM sentiment failed for %s: %s", symbol, e)
        return Sentiment(0.0, {"reason": f"llm error: {e}"}, False)
    score = d["confidence"] * (0.4 * d["current_sentiment"] + 0.6 * d["outlook_sentiment"]) + 0.5 * d["risk_flag"]
    return Sentiment(max(-1.0, min(1.0, score)), d, True)
