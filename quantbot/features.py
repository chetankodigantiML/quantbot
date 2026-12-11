from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20", "ret_60",
    "vol_10", "vol_20", "vol_ratio",
    "sma_5_ratio", "sma_20_ratio", "sma_50_ratio", "sma_200_ratio", "sma_20_50",
    "rsi_14", "macd_hist", "bb_pctb", "atr_14",
    "volume_z20", "hl_range", "close_loc",
    "dist_52w_high", "dist_52w_low",
    "mkt_ret_1", "mkt_ret_5", "mkt_ret_20", "mkt_vol_20", "mkt_sma_200_ratio",
    "rel_ret_5", "rel_ret_20", "beta_60",
    "dow",
    "cs_ret_1", "cs_ret_5", "cs_ret_20", "cs_ret_60", "cs_vol_20", "cs_rsi_14", "cs_volume_z20", "cs_dist_52w_high",
    "cs_dollar_vol_log",
]
CS_SOURCES = ["ret_1", "ret_5", "ret_20", "ret_60", "vol_20", "rsi_14", "volume_z20", "dist_52w_high",
              "dollar_vol_log"]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _per_symbol(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    c, h, l, v = g["close"], g["high"], g["low"], g["volume"]
    r = c.pct_change()
    out = pd.DataFrame(index=g.index)
    for n in (1, 2, 3, 5, 10, 20, 60):
        out[f"ret_{n}"] = c.pct_change(n)
    out["vol_10"] = r.rolling(10).std()
    out["vol_20"] = r.rolling(20).std()
    out["vol_ratio"] = out["vol_10"] / r.rolling(60).std()
    for n in (5, 20, 50, 200):
        out[f"sma_{n}_ratio"] = c / c.rolling(n).mean() - 1
    out["sma_20_50"] = c.rolling(20).mean() / c.rolling(50).mean() - 1
    out["rsi_14"] = _rsi(c) / 100.0
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    out["bb_pctb"] = (c - (mid - 2 * sd)) / (4 * sd)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean() / c
    out["volume_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    out["dollar_vol_log"] = np.log1p((c * v).rolling(20).mean())
    out["hl_range"] = (h - l) / c
    out["close_loc"] = (c - l) / (h - l).replace(0, np.nan)
    out["dist_52w_high"] = c / c.rolling(252, min_periods=120).max() - 1
    out["dist_52w_low"] = c / c.rolling(252, min_periods=120).min() - 1
    out["_r"] = r
    return out


def build_features(bars: pd.DataFrame, market: pd.DataFrame, horizon: int,
                   up_threshold: float = 0.0, with_labels: bool = True, target: str = "excess") -> pd.DataFrame:
    bars = bars.sort_values(["symbol", "date"]).reset_index(drop=True)
    feats = bars.groupby("symbol", group_keys=False)[bars.columns].apply(_per_symbol)
    df = pd.concat([bars, feats], axis=1)

    m = market.sort_values("date").set_index("date")["close"]
    mr = m.pct_change()
    mkt = pd.DataFrame({
        "mkt_ret_1": mr, "mkt_ret_5": m.pct_change(5), "mkt_ret_20": m.pct_change(20),
        "mkt_vol_20": mr.rolling(20).std(), "mkt_sma_200_ratio": m / m.rolling(200).mean() - 1,
        "_mr": mr,
    })
    df = df.merge(mkt, left_on="date", right_index=True, how="left")
    df["rel_ret_5"] = df["ret_5"] - df["mkt_ret_5"]
    df["rel_ret_20"] = df["ret_20"] - df["mkt_ret_20"]

    def _beta(g: pd.DataFrame) -> pd.Series:
        cov = g["_r"].rolling(60).cov(g["_mr"])
        return cov / g["_mr"].rolling(60).var()
    df["beta_60"] = df.groupby("symbol", group_keys=False)[["_r", "_mr"]].apply(_beta)
    df["dow"] = df["date"].dt.dayofweek.astype(float)
    for col in CS_SOURCES:
        df[f"cs_{col}"] = df.groupby("date")[col].rank(pct=True)

    if with_labels:
        fut = df.groupby("symbol")["close"].shift(-horizon)
        df["fwd_ret"] = fut / df["close"] - 1
        mkt_fwd = (m.shift(-horizon) / m - 1).rename("mkt_fwd_ret")
        df = df.merge(mkt_fwd, left_on="date", right_index=True, how="left")
        df["target_ret"] = df["fwd_ret"] - df["mkt_fwd_ret"] if target == "excess" else df["fwd_ret"]
        df["label_up"] = (df["target_ret"] > up_threshold).astype(int)
        df.loc[df["target_ret"].isna(), "label_up"] = -1

    df = df.drop(columns=["_r", "_mr"])
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    return df


def labelled_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.dropna(subset=FEATURES + ["fwd_ret", "target_ret"])
    return out[out["label_up"] >= 0].reset_index(drop=True)
