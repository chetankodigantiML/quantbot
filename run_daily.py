from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from quantbot.config import MARKET_TICKER, MODEL_DIR, REPORT_DIR, SETTINGS, UNIVERSE
from quantbot.data import load_bars
from quantbot.features import build_features
from quantbot.sentiment import get_sentiment, llm_available, warm_up
from train import MODELS, load_model

log = logging.getLogger("daily")


def load_models(name: str):
    meta = json.loads((MODEL_DIR / f"{name}_meta.json").read_text())
    _, Ensemble, _ = load_model(name)
    return (Ensemble.load(MODEL_DIR / f"{name}_classifier", "clf", meta["n_seeds"]),
            Ensemble.load(MODEL_DIR / f"{name}_regressor", "reg", meta["n_seeds"]), meta)


def score_universe(clf, reg, meta) -> pd.DataFrame:
    start = (dt.date.today() - dt.timedelta(days=450)).isoformat()
    bars = load_bars(UNIVERSE + [MARKET_TICKER], start=start, use_cache=False)
    now_ny = pd.Timestamp.now(tz="America/New_York")
    if now_ny.hour < 16 or (now_ny.hour == 16 and now_ny.minute < 15):
        bars = bars[bars["date"] < now_ny.normalize().tz_localize(None)]
    feat = build_features(bars[bars["symbol"] != MARKET_TICKER], bars[bars["symbol"] == MARKET_TICKER],
                          meta["horizon"], with_labels=False)
    latest = feat[feat["date"] == feat["date"].max()].dropna(subset=meta["features"]).copy()
    latest["prob_up"] = clf.predict_proba(latest[meta["features"]])[:, 1]
    latest["pred_ret"] = reg.predict(latest[meta["features"]])
    return latest[["symbol", "date", "close", "prob_up", "pred_ret"]].sort_values("pred_ret", ascending=False)


def other_sweeps(name: str, asof) -> dict:
    out = {}
    for other in MODELS:
        f = REPORT_DIR / f"decisions_{other}_{asof}.csv"
        if other != name and f.exists():
            out[other] = pd.read_csv(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="xgb")
    ap.add_argument("--execute", action="store_true", help="send orders to the Alpaca PAPER account (xgb only)")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--fresh-llm", action="store_true", help="ask the LLM even if another model's sweep scored the stock today")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.execute and args.model != "xgb":
        raise SystemExit("Only the xgb bot trades; the paper account belongs to it. Run the ResNet sweep without --execute.")

    clf, reg, meta = load_models(args.model)
    age = (dt.date.today() - dt.date.fromisoformat(meta["trained_through"])).days
    if age > 45:
        log.warning("Model is %d days old - run train.py --model %s again.", age, args.model)
    thr, min_ret, h = meta["prob_threshold"], meta["min_pred_return"], meta["horizon"]
    scores = score_universe(clf, reg, meta)
    asof = scores["date"].max().date()
    log.info("Scored %d stocks with data as of %s", len(scores), asof)

    broker, held, pending = None, {}, set()
    if args.execute:
        from quantbot.broker import PaperBroker
        broker = PaperBroker()
        acct = broker.account()
        log.info("Paper account: equity $%s, buying power $%s", acct.equity, acct.buying_power)
        held, pending = broker.positions(), broker.open_order_symbols()
        if pending:
            log.info("Open (unfilled) orders for %s - these stocks are skipped this sweep.", sorted(pending))

    others = other_sweeps(args.model, asof)
    reuse = {} if args.fresh_llm else {s: v for d in others.values()
                                       for s, v in d.dropna(subset=["sentiment"]).set_index("symbol")["sentiment"].items()}
    scores["candidate"] = (scores["prob_up"] >= thr) & (scores["pred_ret"] >= min_ret)
    scores["sentiment"] = np.nan
    scores["action"] = "hold" if held else "-"
    ask = scores[scores["candidate"] | scores["symbol"].isin(held)]
    use_llm = not args.no_llm and not ask["symbol"].isin(reuse).all() and llm_available() and warm_up()
    if not args.no_llm and not use_llm and not ask["symbol"].isin(reuse).all():
        log.warning("Local LLM not reachable at %s - continuing without sentiment.", SETTINGS.llm_url)
    for i, row in ask.iterrows():
        if not args.no_llm and row["symbol"] in reuse:
            scores.loc[i, "sentiment"] = reuse[row["symbol"]]
            log.info("LLM %s: %+.2f  (reused from today's other sweep)", row["symbol"], reuse[row["symbol"]])
        elif use_llm:
            s = get_sentiment(row["symbol"], row["prob_up"], row["pred_ret"], h)
            if s.available:
                scores.loc[i, "sentiment"] = s.score
                log.info("LLM %s: %+.2f  %s", row["symbol"], s.score, s.detail.get("reason", ""))
    scores["final_score"] = scores["pred_ret"] * (1 + SETTINGS.sentiment_weight * scores["sentiment"].fillna(0.0))
    veto = scores["sentiment"] < SETTINGS.min_sentiment

    exits = [s for s in held if not (r := scores[scores["symbol"] == s]).empty
             and ((r["prob_up"].iloc[0] < 0.5 and r["pred_ret"].iloc[0] < 0) or veto[r.index[0]])]
    scores.loc[scores["symbol"].isin(exits), "action"] = "SELL (close)"
    free = ~scores["symbol"].isin(held) & ~scores["symbol"].isin(pending)
    buys = scores[scores["candidate"] & free & ~veto].nlargest(SETTINGS.top_k, "final_score")
    scores.loc[buys.index, "action"] = "BUY"
    scores.loc[scores["candidate"] & veto, "action"] = "veto (sentiment)"
    shorts = pd.DataFrame()
    if SETTINGS.allow_shorts:
        shorts = scores[(scores["prob_up"] <= 1 - thr) & (scores["pred_ret"] <= -min_ret) & free].nsmallest(
            SETTINGS.top_k, "final_score")
        scores.loc[shorts.index, "action"] = "SHORT"

    out = REPORT_DIR / f"decisions_{args.model}_{asof}.csv"
    scores.to_csv(out, index=False)
    pd.set_option("display.width", 160)
    print(f"\n=== QuantBot {args.model} sweep - data as of {asof} - threshold P>={thr:.2f}, E[r]>={min_ret:.2%} ===")
    print(scores.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nCandidates: {int(scores['candidate'].sum())} | BUY: {list(buys['symbol'])} | SELL: {exits} | "
          f"SHORT: {list(shorts['symbol']) if len(shorts) else []}")
    for other, d in others.items():
        ob = list(d.loc[d["action"] == "BUY", "symbol"])
        print(f"{other} BUY (same day): {ob} | both: {sorted(set(buys['symbol']) & set(ob))}")
    print(f"Saved {out}")
    if not args.execute:
        print("\nDry run - no orders sent." + (" Use --execute to trade on the Alpaca paper account." if args.model == "xgb" else ""))
        return

    for sym in exits:
        log.info("Closing %s -> order %s", sym, getattr(broker.close(sym), "id", "sent"))
    for _, r in buys.iterrows():
        if broker.tradable(r["symbol"]):
            o = broker.buy_notional(r["symbol"], SETTINGS.position_dollars)
            log.info("BUY %s $%.0f -> order %s (%s)", r["symbol"], SETTINGS.position_dollars, o.id, o.status)
    for _, r in shorts.iterrows():
        qty = int(SETTINGS.position_dollars // r["close"])
        if qty > 0 and broker.tradable(r["symbol"]):
            o = broker.short_qty(r["symbol"], qty)
            log.info("SHORT %s x%d -> order %s (%s)", r["symbol"], qty, o.id, o.status)
    print("Market sweep complete - orders submitted to the paper account.")


if __name__ == "__main__":
    main()
