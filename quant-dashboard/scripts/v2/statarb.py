"""Stat arb gaya Avellaneda–Lee (2010): buang faktor PCA dari return, taruhan balik-ke-rata pada sisa return (s-score OU).
Parameter dari paper, tidak disetel. Mesin yang sama dipakai untuk data per jam dan per hari."""
import math

import numpy as np
import pandas as pd

from .core import pnl, target_vol_weights


def _fit_block(win_R, k):
    """PCA pada korelasi jendela; kembalikan asset-valid, bobot faktor, beta, dan parameter OU per aset."""
    ok = ~np.isnan(win_R).any(axis=0)
    idx = np.where(ok)[0]
    if len(idx) < max(8, k + 3):
        return None
    X = win_R[:, idx]
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    good = sd > 1e-12
    idx, X, mu, sd = idx[good], X[:, good], mu[good], sd[good]
    if len(idx) < max(8, k + 3):
        return None
    Z = (X - mu) / sd
    C = Z.T @ Z / (len(Z) - 1)
    ev, V = np.linalg.eigh(C)
    V = V[:, np.argsort(ev)[::-1][:k]]          # (n, k)
    phi = V / sd[:, None]                        # bobot portofolio faktor
    F = X @ phi                                  # (win, k)
    B = np.linalg.lstsq(F, X, rcond=None)[0].T   # (n, k)
    E = X - F @ B.T                              # residual (win, n)
    Xc = np.cumsum(E, axis=0)
    x0, x1 = Xc[:-1], Xc[1:]
    vx = x0.var(axis=0, ddof=1)
    b = np.where(vx > 0, ((x0 - x0.mean(0)) * (x1 - x1.mean(0))).sum(0) / ((len(x0) - 1) * np.where(vx > 0, vx, 1)), np.nan)
    a = x1.mean(0) - b * x0.mean(0)
    zeta = x1 - a - b * x0
    ok_ar = (b > 0) & (b < 1)
    bb = np.where(ok_ar, b, np.nan)
    m = a / (1 - bb)
    sig_eq = np.sqrt(zeta.var(axis=0, ddof=1) / (1 - bb ** 2))
    half = -math.log(2) / np.log(bb)  # dalam bar
    rev_ok = ok_ar & (half < len(win_R) / 2) & (sig_eq > 0)
    return {"idx": idx, "phi": phi, "B": B, "Xend": Xc[-1], "m": m, "sig": sig_eq, "rev_ok": rev_ok, "half": half}


def run(R, fund, p, win, refit, target, cost_bps, periods, vol_win):
    """R: return per bar (DataFrame). Mengembalikan bobot ter-skala dan return bersih per bar."""
    Rv = R.values.astype(float)
    T, Nn = Rv.shape
    k = p["k"]
    W = np.zeros((T, Nn))
    P = np.zeros(Nn)
    diag = {"refits": 0, "avg_pos": 0.0, "n_open_last": 0}
    t = win
    pos_counts = []
    while t < T:
        fit = _fit_block(Rv[t - win:t], k)
        end = min(T, t + refit)
        if fit is None:
            P[:] = 0
            t = end
            continue
        diag["refits"] += 1
        idx, phi, B = fit["idx"], fit["phi"], fit["B"]
        X = fit["Xend"].copy()
        for bar in range(t, end):
            r = Rv[bar, idx]
            valid = ~np.isnan(r)
            r0 = np.where(valid, r, 0.0)
            eps = r0 - (r0 @ phi) @ B.T
            X = X + np.where(valid, eps, 0.0)
            s = (X - fit["m"]) / fit["sig"]
            s = np.where(fit["rev_ok"] & valid, s, np.nan)
            Pl = P[idx]
            new = Pl.copy()
            new[(Pl == 0) & (s < -p["s_bo"])] = 1
            new[(Pl == 0) & (s > p["s_so"])] = -1
            new[(Pl == 1) & (s > -p["s_sc"])] = 0
            new[(Pl == -1) & (s < p["s_bc"])] = 0
            new[np.isnan(s)] = 0
            P[:] = 0
            P[idx] = new
            hedge = -phi @ (B.T @ new)
            w = new + hedge
            W[bar, idx] = w
            pos_counts.append(int((new != 0).sum()))
        t = end
    diag["avg_pos"] = round(float(np.mean(pos_counts)), 2) if pos_counts else 0.0
    diag["n_open_last"] = int((P != 0).sum())
    W0 = pd.DataFrame(W, index=R.index, columns=R.columns)
    Wt = target_vol_weights(W0, R, target, vol_win, periods, 2.0)
    net, gross, turn = pnl(Wt, R, fund, cost_bps)
    start = Wt.abs().sum(axis=1).gt(0)
    if start.any():
        first = start.idxmax()
        net, gross, turn = net[net.index >= first], gross[gross.index >= first], turn[turn.index >= first]
    return {"net": net, "gross": gross, "turn": turn, "W": Wt, "diag": diag, "P": P.copy(), "cols": list(R.columns)}


def open_positions(res, close_last, top=12):
    rows = []
    for c, v in zip(res["cols"], res["P"]):
        if v != 0:
            rows.append({"coin": c, "side": "long" if v > 0 else "short", "price": round(float(close_last[c]), 6)})
    return rows[:top]
