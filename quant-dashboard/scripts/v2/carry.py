"""Pemanen carry funding (delta-neutral: short perp + beli spot): pegang K koin dengan funding rata-rata 7 hari tertinggi.
Batas atas yang optimistis: P&L basis dan ketersediaan spot TIDAK dimodelkan. Return dihitung terhadap nilai posisi."""
import numpy as np
import pandas as pd

from .core import to_daily


def run(fund, p, cost_bps, coins):
    f = fund[[c for c in coins if c in fund.columns]]
    trail = f.rolling(p["lookback"], min_periods=max(3, p["lookback"] - 2)).mean() * 365
    rk = trail.rank(axis=1, ascending=False, method="first")
    sel = (rk <= p["top_k"]) & (trail > p["min_apr"])
    W = sel.astype(float).div(p["top_k"])
    Wl = W.shift(1).fillna(0.0)
    inc = (Wl * f.fillna(0.0)).sum(axis=1)          # short perp menerima funding positif
    turn = (W - Wl).abs().sum(axis=1)
    net = inc - turn * cost_bps / 1e4
    gross = inc
    ok = trail.notna().any(axis=1)
    first = ok.idxmax() if ok.any() else None
    if first is not None:
        net, gross, turn = net[net.index >= first], gross[gross.index >= first], turn[turn.index >= first]
    return {"net": net, "gross": gross, "turn": turn, "W": W}


def picks(W, trail_last=None, top=8):
    last = W.iloc[-1]
    return [{"coin": c, "weight": round(float(v), 3)} for c, v in last.items() if v > 0][:top]
