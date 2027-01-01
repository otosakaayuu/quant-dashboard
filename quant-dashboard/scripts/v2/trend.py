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


def short_cond_weights(close, btc, p):
    """Short bersyarat: jual koin hanya bila SEMUA lookback negatif DAN BTC di bawah rata-rata 200 hari. Selain itu kas."""
    ret = close.pct_change()
    neg = sum((close / close.shift(l) - 1 < 0).astype(int) for l in p["lookbacks"]) == len(p["lookbacks"])
    ok = ((btc < btc.rolling(p.get("sc_ma", 200), min_periods=p.get("sc_ma", 200)).mean())).reindex(close.index).fillna(False)
    sig = -(neg & ok.to_numpy()[:, None]).astype(float)
    sig = sig.where(close.notna() & close.shift(max(p["lookbacks"])).notna(), 0.0)
    vol = ret.rolling(p["vol_win"], min_periods=20).std() * math.sqrt(365)
    raw = sig / vol
    n_act = close.notna().sum(axis=1).replace(0, np.nan)
    return raw.replace([np.inf, -np.inf], np.nan).div(n_act, axis=0).fillna(0.0), ret


def run(close, fund, p, target, cost_bps, long_only, btc=None, fund_fill=0.0):
    if long_only == "short_cond":
        w0, ret = short_cond_weights(close, btc, p)
    else:
        w0, ret = trend_weights(close, p, long_only)
    W = target_vol_weights(w0, ret, target, p["port_vol_win"], 365, p.get("max_gross", 2.0))
    # funding yang tidak tercatat diisi konstanta konservatif (bukan 0), supaya backtest lama tidak bebas biaya funding
    net, gross, turn = pnl(W, ret, fund.fillna(fund_fill), cost_bps)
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
