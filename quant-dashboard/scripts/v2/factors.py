"""Multi-faktor lintas koin: momentum, reversal pendek, volatilitas rendah, carry funding.
Arah faktor ditetapkan di muka (bukan dari data): beli yang momentumnya tinggi, kalah dalam 5 hari, volatilitas rendah, funding rendah."""
import math

import numpy as np
import pandas as pd

from .core import N, pnl, target_vol_weights


def factor_frames(close, fund, p):
    ret = close.pct_change()
    return {
        "mom": close / close.shift(p["mom_days"]) - 1,
        "rev": -(close / close.shift(p["rev_days"]) - 1),
        "lowvol": -ret.rolling(p["vol_days"]).std(),
        "carry": -fund.rolling(p["carry_days"], min_periods=int(p["carry_days"] * 0.6)).mean(),
    }


def _z(df):
    r = df.rank(axis=1)
    return r.sub(r.mean(axis=1), axis=0).div(r.std(axis=1).replace(0, np.nan), axis=0)


def _weights(score, reb):
    """Beli sepertiga teratas, jual sepertiga terbawah, bobot sama; rebalance tiap `reb` hari."""
    n = score.notna().sum(axis=1)
    rk = score.rank(axis=1, method="first")
    q = (n / 3).round()
    longm = rk.gt((n - q), axis=0)
    shortm = rk.le(q, axis=0)
    long_w = longm.div(longm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    short_w = shortm.div(shortm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    W = 0.5 * (long_w - short_w)
    W[n < 9] = 0.0
    keep = np.arange(len(W)) % reb == 0
    W = W.where(pd.Series(keep, index=W.index), np.nan).ffill().fillna(0.0)
    return W


def run(close, fund, p, target, cost_bps):
    ret = close.pct_change()
    F = factor_frames(close, fund, p)
    Z = {k: _z(v) for k, v in F.items()}
    comp = sum(Z.values()) / len(Z)
    comp = comp.where(sum(v.notna().astype(int) for v in Z.values()) >= 3)
    out = {}
    for name, sc in list(Z.items()) + [("composite", comp)]:
        W0 = _weights(sc, p["rebalance_days"])
        W = target_vol_weights(W0, ret, target, 60, 365, 2.0)
        net, gross, turn = pnl(W, ret, fund, cost_bps)
        first = W.abs().sum(axis=1).gt(0)
        if first.any():
            f0 = first.idxmax()
            net, gross, turn = net[net.index >= f0], gross[gross.index >= f0], turn[turn.index >= f0]
        out[name] = {"net": net, "gross": gross, "turn": turn, "W": W, "score": sc}
    # IC mingguan (tidak tumpang tindih)
    fwd = close.shift(-p["rebalance_days"]) / close - 1
    ics = {}
    for name, sc in list(F.items()) + [("composite", comp)]:
        rows = []
        for i in range(0, len(close), p["rebalance_days"]):
            d = close.index[i]
            a, b = sc.loc[d], fwd.loc[d]
            m = a.notna() & b.notna()
            if m.sum() >= 9:
                rows.append((d, a[m].rank().corr(b[m].rank())))
        s = pd.Series(dict(rows)).dropna()
        if len(s) >= 12:
            t = float(s.mean() / (s.std(ddof=1) / math.sqrt(len(s))))
            ics[name] = {"ic": round(float(s.mean()), 4), "t": round(t, 2), "p": round(2 * (1 - N.cdf(abs(t))), 4), "n": int(len(s))}
        else:
            ics[name] = {"ic": None, "t": None, "p": 1.0, "n": int(len(s))}
    return out, ics


def bh(pvals, q=0.10):
    order = np.argsort(pvals)
    m = len(pvals)
    ok = np.zeros(m, bool)
    cut = -1
    for rank, i in enumerate(order, 1):
        if pvals[i] <= q * rank / m:
            cut = rank
    for rank, i in enumerate(order, 1):
        if rank <= cut:
            ok[i] = True
    return ok
