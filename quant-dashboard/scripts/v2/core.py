"""Metrik, biaya, target volatilitas, dan evaluasi maju yang dipakai semua strategi v2."""
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

N = NormalDist()
EG = 0.5772156649015329


def sharpe(r, periods=365):
    r = np.asarray(pd.Series(r).dropna(), float)
    if len(r) < 3:
        return 0.0
    s = r.std(ddof=1)
    return float(r.mean() / s * math.sqrt(periods)) if s > 0 else 0.0


def max_dd(r):
    r = pd.Series(r).dropna()
    if r.empty:
        return 0.0
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def boot_ci(r, periods=365, B=300, level=0.90, seed=11):
    """Selang Sharpe dari bootstrap blok (menjaga autokorelasi)."""
    r = np.asarray(pd.Series(r).dropna(), float)
    n = len(r)
    if n < 40:
        return None, None
    L = max(2, int(round(n ** 0.5)))
    nb = int(math.ceil(n / L))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (B, nb))
    idx = ((starts[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(B, -1)[:, :n]
    x = r[idx]
    sd = x.std(axis=1, ddof=1)
    sr = np.where(sd > 0, x.mean(axis=1) / np.where(sd > 0, sd, 1) * math.sqrt(periods), 0.0)
    a = (1 - level) / 2
    return float(np.quantile(sr, a)), float(np.quantile(sr, 1 - a))


def psr(sr, sr0, T, skew, kurt):
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return N.cdf((sr - sr0) * math.sqrt(T - 1) / denom)


def dsr(r, k):
    """Deflated Sharpe: peluang Sharpe sebenarnya > 0 setelah memperhitungkan k percobaan (per hari)."""
    r = np.asarray(pd.Series(r).dropna(), float)
    T = len(r)
    sd = r.std(ddof=1) if T > 2 else 0
    if T < 30 or sd <= 0:
        return None
    sr = r.mean() / sd
    z = (r - r.mean()) / sd
    skew, kurt = float((z ** 3).mean()), float((z ** 4).mean())
    k = max(1, int(k))
    if k < 2:
        sr0 = 0.0
    else:
        sr0 = math.sqrt(1.0 / (T - 1)) * ((1 - EG) * N.inv_cdf(1 - 1 / k) + EG * N.inv_cdf(1 - 1 / (k * math.e)))
    return float(psr(sr, sr0, T, skew, kurt))


def alpha_beta(r, m, periods=365):
    """r = a + b*m. Alpha disetahunkan; t-stat OLS biasa (indikatif)."""
    d = pd.concat([pd.Series(r), pd.Series(m)], axis=1, keys=["r", "m"]).dropna()
    n = len(d)
    if n < 40 or d["m"].std() <= 0:
        return None
    x, y = d["m"].values, d["r"].values
    b = float(np.cov(x, y, ddof=1)[0, 1] / x.var(ddof=1))
    a = float(y.mean() - b * x.mean())
    e = y - a - b * x
    se_a = math.sqrt(e.var(ddof=2) / n * (1 + x.mean() ** 2 / x.var(ddof=1)))
    return {"alpha_ann": round(a * periods, 4), "beta": round(b, 3), "alpha_t": round(a / se_a, 2) if se_a > 0 else None, "n": n}


def regimes(r, btc_close, win=60):
    """Kinerja saat pasar (BTC 60 hari terakhir) naik vs turun; kondisi diketahui sehari sebelumnya."""
    r = pd.Series(r).dropna()
    reg = (btc_close / btc_close.shift(win) - 1).shift(1).reindex(r.index)
    out = {}
    for name, mask in (("naik", reg > 0), ("turun", reg <= 0)):
        x = r[mask.fillna(False)]
        out[name] = {"n": int(len(x)), "ann_ret": round(float(x.mean() * 365), 4) if len(x) else None,
                     "sharpe": round(sharpe(x), 2) if len(x) > 20 else None}
    return out


def stats(r, periods=365):
    r = pd.Series(r).dropna()
    if len(r) < 3:
        return {"n": int(len(r))}
    lo, hi = boot_ci(r, periods)
    sd = float(r.std(ddof=1))
    return {"n": int(len(r)), "ann_ret": round(float(r.mean() * periods), 4), "ann_vol": round(sd * math.sqrt(periods), 4),
            "sharpe": round(sharpe(r, periods), 2), "ci_lo": None if lo is None else round(lo, 2), "ci_hi": None if hi is None else round(hi, 2),
            "max_dd": round(max_dd(r), 4)}


def z_for_k(k, alpha=0.05):
    return N.inv_cdf(1 - alpha / max(1, k))


def forward_eval(r, lock, z, min_days):
    f = pd.Series(r).dropna()
    f = f[f.index >= pd.Timestamp(lock)]
    n = int(len(f))
    out = {"n_fwd": n, "ret_fwd": None, "sharpe_fwd": None, "se": None, "lower": None, "needed": None, "status": "menunggu"}
    if n < 2:
        return out
    out["ret_fwd"] = round(float((1 + f).prod() - 1), 4)
    sd = float(f.std(ddof=1))
    if n >= 20 and sd > 0:
        sr = float(f.mean() / sd * math.sqrt(365))
        se = math.sqrt((1 + 0.5 * sr * sr) / (n / 365))
        out.update({"sharpe_fwd": round(sr, 2), "se": round(se, 2), "lower": round(sr - z * se, 2), "needed": round(z * se, 2)})
        if n >= min_days:
            if sr - z * se > 0:
                out["status"] = "lulus"
            elif sr + z * se < 0:
                out["status"] = "gagal"
    return out


def days_needed(sr, z, haircut=0.5):
    """Perkiraan hari uji maju agar batas bawah Sharpe > 0 bila Sharpe sebenarnya = haircut x Sharpe backtest."""
    s = sr * haircut
    if s is None or s <= 0.05:
        return None
    years = z * z * (1 + 0.5 * s * s) / (s * s)
    d = int(math.ceil(years * 365))
    return d if d <= 3650 else None


def target_vol_weights(W, R, target, win, periods, max_gross=2.0):
    """Skala bobot agar volatilitas realisasi (jendela mundur, tertunda satu bar) mendekati target. W, R: DataFrame."""
    pre = (W.shift(1) * R.fillna(0)).sum(axis=1)
    vol = pre.rolling(win, min_periods=max(10, win // 3)).std() * math.sqrt(periods)
    scale = (target / vol).replace([np.inf, -np.inf], np.nan).clip(upper=max_gross * 2)
    W2 = W.mul(scale, axis=0)
    gross = W2.abs().sum(axis=1)
    cap = (max_gross / gross).clip(upper=1.0).fillna(1.0)
    return W2.mul(cap, axis=0).fillna(0.0)


def pnl(W, R, fund=None, cost_bps=0.0):
    """Return bersih per bar: bobot kemarin x return, dikurangi funding (long bayar bila positif) dan biaya turnover."""
    Wl = W.shift(1).fillna(0.0)
    gross = (Wl * R.fillna(0.0)).sum(axis=1)
    f = (Wl * fund.reindex_like(R).fillna(0.0)).sum(axis=1) if fund is not None else 0.0 * gross
    turn = (W.fillna(0.0) - Wl).abs().sum(axis=1)
    net = gross - f - turn * cost_bps / 1e4
    return net, gross - f, turn


def to_daily(r):
    r = pd.Series(r)
    return (1 + r).groupby(r.index.normalize()).prod() - 1
