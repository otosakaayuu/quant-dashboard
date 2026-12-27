"""Trend ansambel: rata-rata tanda return banyak lookback (tanpa memilih satu pemenang), bobot 1/volatilitas,
lalu seluruh portofolio diskalakan ke target volatilitas. Dua varian dijalankan: long-short dan long-only."""
import math

import numpy as np
import pandas as pd

from .core import pnl, target_vol_weights


def trend_weights(close, p, long_only):
    ret = close.pct_change()
    sig = sum(np.sign(close / close.shift(l) - 1) for l in p["lookbacks"]) / len(p["lookbacks"])
    if long_only:
        sig = sig.clip(lower=0)
    vol = ret.rolling(p["vol_win"], min_periods=20).std() * math.sqrt(365)
    raw = sig / vol
    n_act = raw.notna().sum(axis=1).replace(0, np.nan)
    return raw.div(n_act, axis=0).fillna(0.0), ret


def run(close, fund, p, target, cost_bps, long_only):
    w0, ret = trend_weights(close, p, long_only)
    W = target_vol_weights(w0, ret, target, p["port_vol_win"], 365, p.get("max_gross", 2.0))
    net, gross, turn = pnl(W, ret, fund, cost_bps)
    first = W.abs().sum(axis=1).gt(0).idxmax() if W.abs().sum(axis=1).gt(0).any() else None
    if first is not None:
        net, gross, turn = net[net.index >= first], gross[gross.index >= first], turn[turn.index >= first]
    return {"net": net, "gross": gross, "turn": turn, "W": W, "ret": ret}


def positions(W, close, top=12):
    last = W.iloc[-1]
    rows = [{"coin": c, "weight": round(float(v), 4), "side": "long" if v > 0 else "short", "price": round(float(close[c].iloc[-1]), 6)}
            for c, v in last.items() if abs(v) > 1e-9]
    rows.sort(key=lambda r: -abs(r["weight"]))
    return rows[:top], int(len(rows))
