"""Hitung uji trend (T1), faktor (F1), funding (B1/B2b), dan sinyal paper dari CSV di data/.
Hasil ditulis ke docs/data.json untuk dashboard. Tidak memakai API key, tidak mengirim order.

Prinsip: sinyal di hari t-1 baru dipakai di hari t; biaya, slippage, dan funding selalu masuk.
Bila lock_date kosong, semua hasil berstatus EKSPLORASI (bukan bukti). Setelah lock_date diisi,
data sesudah tanggal itu menjadi uji maju (forward) yang tidak dipakai untuk memilih parameter.
"""
import datetime as dt
import itertools
import json
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from common import DATA_DIR, OUT_FILE, load_config

ANN = 365
N = NormalDist()
DAY = 86_400_000


# ---------- statistik ----------
def sharpe_ann(r, periods=ANN):
    r = pd.Series(r).dropna()
    s = r.std(ddof=1)
    if len(r) < 3 or not s or s <= 0:
        return 0.0
    return float(r.mean() / s * math.sqrt(periods))


def max_drawdown(r):
    r = pd.Series(r).dropna()
    if r.empty:
        return 0.0
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def psr(sr, sr0, T, skew, kurt):
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return N.cdf((sr - sr0) * math.sqrt(T - 1) / denom)


def dsr(returns, trial_sr_pp, k_total):
    """Deflated Sharpe Ratio (Bailey dan Lopez de Prado). Semua Sharpe per periode (harian)."""
    r = np.asarray(pd.Series(returns).dropna(), float)
    T = len(r)
    sd = r.std(ddof=1)
    if T < 30 or sd <= 0 or k_total < 2:
        return None
    sr = r.mean() / sd
    z = (r - r.mean()) / sd
    skew, kurt = float((z ** 3).mean()), float((z ** 4).mean())
    v = float(np.var(trial_sr_pp, ddof=1)) if len(trial_sr_pp) > 1 else 0.0
    eg = 0.5772156649015329
    sr0 = math.sqrt(v) * ((1 - eg) * N.inv_cdf(1 - 1 / k_total) + eg * N.inv_cdf(1 - 1 / (k_total * math.e)))
    return float(psr(sr, sr0, T, skew, kurt))


def half_life(x):
    """Half-life (hari) dari AR(1). None bila persisten (tidak meluruh) atau data kurang."""
    x = pd.Series(x).dropna()
    if len(x) < 30:
        return None
    z, y = x.values[:-1], x.values[1:]
    zc, yc = z - z.mean(), y - y.mean()
    den = float((zc ** 2).sum())
    if den <= 0:
        return None
    phi = float((zc * yc).sum() / den)
    if phi >= 1:
        return None
    if phi <= 0:
        return 0.0
    return math.log(0.5) / math.log(phi)


def required_half_life(spread_annual_pct, cost=0.002):
    """Half-life minimal (hari) agar selisih funding yang meluruh menutup biaya buka-tutup (0,20%)."""
    s = abs(spread_annual_pct) / 100
    return None if s <= 0 else cost * math.log(2) * ANN / s


def bh_pass(pvals, q=0.10):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    kmax = 0
    for rank, i in enumerate(order, 1):
        if pvals[i] <= q * rank / m:
            kmax = rank
    ok = set(order[:kmax])
    return [i in ok for i in range(m)]


# ---------- data ----------
def load_panel(coins, min_days, data_dir=None):
    data_dir = data_dir or DATA_DIR
    start_today = int(dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
    closes, funds, skipped = {}, {}, {}
    for c in coins:
        p = data_dir / f"candles_{c}_1d.csv"
        if not p.exists():
            skipped[c] = "tidak ada data"
            continue
        df = pd.read_csv(p)
        df = df[df["t"] < start_today]  # buang candle hari ini yang belum selesai
        if len(df) < min_days:
            skipped[c] = f"riwayat {len(df)} hari < {min_days}"
            continue
        idx = pd.DatetimeIndex(pd.to_datetime(df["t"], unit="ms")).normalize()
        s = pd.Series(df["c"].values, index=idx)
        closes[c] = s[~s.index.duplicated(keep="last")]
        fp = data_dir / f"funding_hl_{c}.csv"
        if fp.exists():
            f = pd.read_csv(fp)
            fi = pd.DatetimeIndex(pd.to_datetime(f["time"], unit="ms")).normalize()
            g = pd.Series(f["rate"].values, index=fi).groupby(level=0)
            day = g.sum()
            day[g.count() < 20] = np.nan  # hari dengan data funding bolong dianggap tidak diketahui
            funds[c] = day
    if not closes:
        return pd.DataFrame(), pd.DataFrame(), skipped
    close = pd.DataFrame(closes).sort_index()
    fund = pd.DataFrame(funds).reindex(close.index) if funds else pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    fund = fund.reindex(columns=close.columns)
    return close, fund, skipped


def load_lighter_daily(coins, data_dir=None):
    """Funding Lighter per jam -> jumlah harian. Tanda: direction 'long' = long membayar (positif)."""
    data_dir = data_dir or DATA_DIR
    out = {}
    for c in coins:
        p = data_dir / f"funding_lighter_{c}.csv"
        if not p.exists():
            continue
        f = pd.read_csv(p)
        sign = np.where(f["direction"].astype(str).str.lower() == "short", -1.0, 1.0)
        rate = f["rate"].abs().values * sign
        idx = pd.DatetimeIndex(pd.to_datetime(f["time"], unit="ms")).normalize()
        g = pd.Series(rate, index=idx).groupby(level=0)
        day = g.sum()
        day[g.count() < 20] = np.nan
        out[c] = day
    return out


# ---------- trend ----------
def trend_backtest(close, fund, lookback, target_vol, long_only, cost_bps, max_gross=2.0):
    """Trend lambat multi-aset. Bobot per aset = tanda momentum x target_vol / vol / jumlah aset.
    Mengembalikan (return harian, pnl per koin, bobot target di akhir tiap hari)."""
    fund = fund.fillna(0.0)
    ret = close.pct_change()
    sig = np.sign(close / close.shift(lookback) - 1)
    if long_only:
        sig = sig.clip(lower=0)
    vol = ret.rolling(20).std() * math.sqrt(ANN)
    n = close.notna().sum(axis=1).clip(lower=1)
    w = (sig * (target_vol / vol)).replace([np.inf, -np.inf], np.nan).div(n, axis=0)
    gross = w.abs().sum(axis=1)
    scale = (max_gross / gross.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    w = w.mul(scale, axis=0)
    pos = w.shift(1).fillna(0.0)  # sinyal hari t-1 dipakai di hari t
    turn = (pos - pos.shift(1).fillna(0.0)).abs()
    per_coin = pos * ret.fillna(0.0) - pos * fund - turn * (cost_bps / 1e4)
    daily = per_coin.sum(axis=1)
    active = pos.abs().sum(axis=1) > 0
    if not active.any():
        return daily.iloc[0:0], per_coin.iloc[0:0], w
    first = active.idxmax()
    return daily.loc[first:], per_coin.loc[first:], w


def split_by_lock(s, lock):
    if lock is None:
        return s, s.iloc[0:0]
    return s[s.index < lock], s[s.index >= lock]


def run_trend(cfg, close, fund, bench="BTC"):
    lock = pd.Timestamp(cfg["lock_date"]) if cfg.get("lock_date") else None
    cost = cfg["fee_taker_bps"] + cfg["slippage_bps"]
    g = cfg["trend_grid"]
    trials, series = [], {}
    for L, v, mode in itertools.product(g["lookbacks"], g["vols"], g["modes"]):
        daily, pc, _ = trend_backtest(close, fund, L, v, mode == "long_only", cost)
        sel, fwd = split_by_lock(daily, lock)
        sd = sel.std(ddof=1) if len(sel) > 2 else 0
        trials.append({"lookback": L, "vol": v, "mode": mode, "n_sel": int(len(sel)),
                       "sharpe_sel": sharpe_ann(sel), "sr_pp": float(sel.mean() / sd) if sd and sd > 0 else 0.0,
                       "sharpe_fwd": sharpe_ann(fwd) if len(fwd) > 30 else None})
        series[(L, v, mode)] = (daily, pc)
    trials_ok = [t for t in trials if t["n_sel"] >= 120]
    if not trials_ok:
        return {"status": "data kurang", "detail": "Riwayat seleksi kurang dari 120 hari setelah masa pemanasan."}, None
    best = max(trials_ok, key=lambda t: t["sharpe_sel"])
    key = (best["lookback"], best["vol"], best["mode"])
    daily, pc = series[key]
    sel, fwd = split_by_lock(daily, lock)
    k_total = len(trials) + int(cfg.get("extra_trials", 0))
    d = dsr(sel, [t["sr_pp"] for t in trials_ok], k_total)

    gates = []
    gates.append({"id": "DSR", "text": f"DSR di data seleksi ≥ 0,95 (K = {k_total})",
                  "status": "menunggu" if d is None else ("lulus" if d >= 0.95 else "gagal"),
                  "value": None if d is None else round(d, 3)})
    # ketahanan terhadap lookback ±25%
    drops = []
    for f in (0.75, 1.25):
        L2 = max(2, int(round(best["lookback"] * f)))
        d2, _, _ = trend_backtest(close, fund, L2, best["vol"], best["mode"] == "long_only", cost)
        s2 = sharpe_ann(split_by_lock(d2, lock)[0])
        drops.append((L2, s2))
    s0 = best["sharpe_sel"]
    if s0 > 0:
        worst = max((s0 - s2) / s0 for _, s2 in drops)
        gates.append({"id": "ROB", "text": "Sharpe turun < 30% bila lookback bergeser ±25%",
                      "status": "lulus" if worst < 0.30 else "gagal", "value": round(worst, 3)})
    else:
        gates.append({"id": "ROB", "text": "Sharpe turun < 30% bila lookback bergeser ±25%",
                      "status": "gagal", "value": None, "note": "Sharpe seleksi ≤ 0"})
    nf = len(fwd)
    if lock is None:
        for gid, text in (("FWD", "Sharpe bersih uji maju ≥ 0,5"), ("DDF", "Drawdown uji maju ≤ 2× drawdown seleksi")):
            gates.append({"id": gid, "text": text, "status": "menunggu", "note": "lock_date belum diisi (mode eksplorasi)"})
    elif nf < 90:
        for gid, text in (("FWD", "Sharpe bersih uji maju ≥ 0,5"), ("DDF", "Drawdown uji maju ≤ 2× drawdown seleksi")):
            gates.append({"id": gid, "text": text, "status": "menunggu", "note": f"uji maju baru {nf} hari (butuh ≥ 90)"})
    else:
        sf = sharpe_ann(fwd)
        gates.append({"id": "FWD", "text": "Sharpe bersih uji maju ≥ 0,5", "status": "lulus" if sf >= 0.5 else "gagal", "value": round(sf, 2)})
        ddr = abs(max_drawdown(fwd)) / max(1e-9, abs(max_drawdown(sel)))
        gates.append({"id": "DDF", "text": "Drawdown uji maju ≤ 2× drawdown seleksi", "status": "lulus" if ddr <= 2 else "gagal", "value": round(ddr, 2)})
    # tanpa kontributor terbesar
    eval_pc = pc[pc.index >= lock] if (lock is not None and nf >= 90) else pc[pc.index < lock] if lock is not None else pc
    contrib = eval_pc.sum()
    if len(contrib) > 1 and len(eval_pc) > 0:
        top = contrib.idxmax()
        rest = float(contrib.drop(top).sum())
        where = "uji maju" if (lock is not None and nf >= 90) else "data seleksi"
        gates.append({"id": "TOP", "text": f"Tetap positif tanpa kontributor terbesar ({top}), diukur di {where}",
                      "status": "lulus" if rest > 0 else "gagal", "value": round(rest, 3)})
    all_pass = all(x["status"] == "lulus" for x in gates)
    verdict = "LULUS semua gerbang" if all_pass else ("MENUNGGU data" if any(x["status"] == "menunggu" for x in gates) and not any(x["status"] == "gagal" for x in gates) else "BELUM lulus")

    eq = (1 + daily).cumprod()
    wk = eq.iloc[::7]
    btc = None
    if bench in close.columns:
        b = close[bench].reindex(eq.index).dropna()
        if len(b):
            btc = (b / b.iloc[0]).reindex(wk.index).ffill()
    ann_vol = float(daily.std() * math.sqrt(365)) if len(daily) > 30 else None
    ann_ret = float(eq.iloc[-1] ** (365 / max(len(eq), 1)) - 1) if len(eq) > 30 else None
    btc_m = None
    if bench in close.columns and ann_vol:
        br = close[bench].reindex(eq.index).pct_change().fillna(0)
        bv = float(br.std() * math.sqrt(365))
        if bv > 0:
            btc_m = ((1 + br * (ann_vol / bv)).cumprod()).reindex(wk.index).ffill()
    out = {"status": "ok", "verdict": verdict, "best": {k: best[k] for k in ("lookback", "vol", "mode", "sharpe_sel", "sharpe_fwd", "n_sel")},
           "max_dd_sel": round(max_drawdown(sel), 4), "max_dd_fwd": round(max_drawdown(fwd), 4) if len(fwd) > 5 else None,
           "n_fwd": int(nf), "k_total": k_total, "gates": gates,
           "trials": sorted([{k: t[k] for k in ("lookback", "vol", "mode", "sharpe_sel", "sharpe_fwd")} for t in trials],
                            key=lambda t: -t["sharpe_sel"]),
           "equity": {"dates": [d.strftime("%Y-%m-%d") for d in wk.index], "strategy": [round(float(x), 4) for x in wk.values],
                      "btc": None if btc is None else [round(float(x), 4) for x in btc.values],
                      "btc_matched": None if btc_m is None else [round(float(x), 4) for x in btc_m.values]},
           "ann_vol": None if ann_vol is None else round(ann_vol, 4), "ann_ret": None if ann_ret is None else round(ann_ret, 4)}
    return out, daily


def run_paper(cfg, close, fund, p=None):
    p = p or cfg["paper"]
    cost = cfg["fee_taker_bps"] + cfg["slippage_bps"]
    daily, _, w = trend_backtest(close, fund, p["lookback"], p["target_vol"], p["long_only"], cost)
    if daily.empty:
        return {"status": "data kurang"}
    last_w = w.iloc[-1].dropna()
    rows = [{"coin": c, "weight": round(float(v), 4), "side": "long" if v > 0 else "short", "price": round(float(close[c].iloc[-1]), 6)}
            for c, v in last_w.items() if abs(v) > 1e-9]
    rows.sort(key=lambda r: -abs(r["weight"]))
    lock = pd.Timestamp(cfg["lock_date"]) if cfg.get("lock_date") else None
    since_lock = None
    if lock is not None:
        f = daily[daily.index >= lock]
        since_lock = round(float((1 + f).prod() - 1), 4) if len(f) else None
    return {"status": "ok", "config": p, "as_of": close.index[-1].strftime("%Y-%m-%d"), "signals": rows,
            "flat": int(len(last_w) - len(rows)), "gross": round(float(last_w.abs().sum()), 3),
            "ret_30d": round(float((1 + daily.tail(30)).prod() - 1), 4), "ret_since_lock": since_lock,
            "note": "Konfigurasi paper ditetapkan di config.json sebelum melihat hasil. Ini catatan sinyal, bukan order."}


# ---------- faktor ----------
def run_factor(cfg, close, fund):
    if close.shape[1] < 10:
        return {"status": "data kurang", "detail": f"Hanya {close.shape[1]} koin (butuh ≥ 10)."}
    lock = pd.Timestamp(cfg["lock_date"]) if cfg.get("lock_date") else None
    cost = (cfg["fee_taker_bps"] + cfg["slippage_bps"]) / 1e4
    dirs = cfg["factor_dir"]
    ret = close.pct_change()
    vol = ret.rolling(30).std()
    fwd7 = close.shift(-7) / close - 1
    factors = {"mom20": close / close.shift(20) - 1, "mom60": close / close.shift(60) - 1, "funding30": fund.rolling(30, min_periods=20).mean()}
    dates = list(close.index[60::7])
    dates = [d for d in dates if d in fwd7.index and fwd7.loc[d].notna().sum() >= 10]
    rows, pvals = [], []
    for name, F in factors.items():
        ics = {}
        for d in dates:
            f, r = F.loc[d], fwd7.loc[d]
            m = f.notna() & r.notna()
            if m.sum() >= 10:
                ics[d] = f[m].rank().corr(r[m].rank())
        ic = pd.Series(ics).dropna()
        sel, fw = split_by_lock(ic, lock)
        use = sel
        if len(use) < 10:
            rows.append({"factor": name, "n": len(use), "ic": None, "t": None, "p": None})
            pvals.append(1.0)
            continue
        t = float(use.mean() / (use.std(ddof=1) / math.sqrt(len(use))))
        p = 2 * (1 - N.cdf(abs(t)))
        rows.append({"factor": name, "n": int(len(use)), "ic": round(float(use.mean()), 4), "t": round(t, 2), "p": round(p, 4),
                     "ic_fwd": round(float(fw.mean()), 4) if len(fw) >= 5 else None, "n_fwd": int(len(fw))})
        pvals.append(p)
    passes = bh_pass(pvals, 0.10)
    for r, ok in zip(rows, passes):
        r["bh_pass"] = bool(ok and r["ic"] is not None and r["ic"] * dirs[r["factor"]] > 0)
    # spread long/short tercile, dua skema bobot
    btc7 = fwd7["BTC"] if "BTC" in fwd7.columns else None
    spreads = []
    for name, F in factors.items():
        for scheme in ("rank", "invvol"):
            prev = pd.Series(dtype=float)
            rets, btcs, idx = [], [], []
            for d in dates:
                f, r = F.loc[d], fwd7.loc[d]
                m = (f.notna() & r.notna())
                if scheme == "invvol":
                    m &= vol.loc[d].notna() & (vol.loc[d] > 0)
                if m.sum() < 10:
                    continue
                f2 = f[m] * dirs[name]
                k = max(1, int(m.sum() // 3))
                order = f2.sort_values()
                lo, hi = order.index[:k], order.index[-k:]
                w = pd.Series(0.0, index=close.columns)
                if scheme == "invvol":
                    iv = 1 / vol.loc[d]
                    w[hi] = 0.5 * iv[hi] / iv[hi].sum()
                    w[lo] = -0.5 * iv[lo] / iv[lo].sum()
                else:
                    w[hi] = 0.5 / k
                    w[lo] = -0.5 / k
                turnover = float((w - prev.reindex(w.index).fillna(0.0)).abs().sum())
                prev = w
                rets.append(float((w * r.fillna(0.0)).sum()) - turnover * cost)
                btcs.append(float(btc7.loc[d]) if btc7 is not None and pd.notna(btc7.loc[d]) else np.nan)
                idx.append(d)
            s = pd.Series(rets, index=idx)
            sel, fw = split_by_lock(s, lock)
            beta = None
            if btc7 is not None and len(sel) > 20:
                b = pd.Series(btcs, index=idx).reindex(sel.index)
                mm = b.notna()
                if mm.sum() > 20 and b[mm].var() > 0:
                    beta = round(float(np.cov(sel[mm], b[mm])[0, 1] / b[mm].var()), 3)
            spreads.append({"factor": name, "scheme": "peringkat" if scheme == "rank" else "bobot 1/vol", "n": int(len(sel)),
                            "sharpe": round(sharpe_ann(sel, 52), 2) if len(sel) > 10 else None,
                            "sharpe_fwd": round(sharpe_ann(fw, 52), 2) if len(fw) >= 13 else None,
                            "beta_btc": beta})
    return {"status": "ok", "ic": rows, "spreads": spreads, "k": len(spreads),
            "note": "Daftar koin tetap (bias bertahan hidup), tanpa funding sisi short; indikatif, bukan uji sah. Arah faktor ditetapkan di config.json."}


# ---------- funding ----------
def run_funding(cfg, close, fund, lighter):
    rows = []
    scale = 1.0
    ratios = []
    for c in close.columns:
        if c in lighter and c in fund.columns:
            a = fund[c].abs().dropna()
            b = lighter[c].abs().dropna()
            both = pd.concat([a, b], axis=1, join="inner").dropna()
            if len(both) >= 20 and both.iloc[:, 0].median() > 0:
                ratios.append(float(both.iloc[:, 1].median() / both.iloc[:, 0].median()))
    if ratios and 30 <= float(np.median(ratios)) <= 300:
        scale = 0.01  # Lighter kemungkinan memberi rate dalam persen, bukan pecahan
    for c in close.columns:
        x = (fund[c] * ANN * 100).dropna() if c in fund.columns else pd.Series(dtype=float)
        if len(x) < 30:
            continue
        row = {"coin": c, "cur7": round(float(x.tail(7).mean()), 1), "avg30": round(float(x.tail(30).mean()), 1),
               "n_days": int(len(x)), "half_life": None, "lighter": None}
        hl = half_life(x.tail(180))
        row["half_life"] = None if hl is None else round(hl, 2)
        if c in lighter:
            b = (lighter[c] * scale * ANN * 100).dropna()
            both = pd.concat([x, b], axis=1, join="inner").dropna()
            if len(both) >= 20:
                s = both.iloc[:, 0] - both.iloc[:, 1]
                big = s[s.abs() > 8]
                ref = float(big.abs().mean()) if len(big) else float(s.abs().mean())
                hs = half_life(s)
                req = required_half_life(ref)
                enough = len(big) >= 100
                if hs is None:
                    st = "selisih persisten atau data kurang"
                elif req is not None and hs >= req and enough:
                    st = "lulus"
                elif req is not None and hs >= req:
                    st = f"half-life cukup, tapi hari selisih >8% baru {len(big)} (butuh ≥ 100)"
                else:
                    st = "half-life terlalu pendek untuk menutup biaya"
                row["lighter"] = {"n": int(len(both)), "mean": round(float(s.mean()), 1), "days_gt8": int(len(big)),
                                "ref_spread": round(ref, 1), "half_life": None if hs is None else round(hs, 2),
                                "required": None if req is None else round(req, 2), "status": st}
        rows.append(row)
    if not rows:
        return {"status": "data kurang"}
    rows.sort(key=lambda r: -abs(r["avg30"]))
    hls = [r["half_life"] for r in rows if r["half_life"] is not None]
    return {"status": "ok", "rows": rows, "median_half_life": None if not hls else round(float(np.median(hls)), 2),
            "lighter_coins": int(sum(1 for r in rows if r["lighter"])), "lighter_scale": scale,
            "breakeven": [{"spread": s, "half_life": round(required_half_life(s), 1)} for s in (10, 20, 30, 60)],
            "note": "Funding dalam % setahun (positif = long membayar). Biaya taker buka-tutup dua venue dianggap 0,20%. Data Lighter: tanda dari kolom direction, belum diverifikasi ke dokumentasi."}


# ---------- TradFi (dex HIP-3, mis. trade.xyz) ----------
def run_tradfi(cfg, data_dir=None):
    tf = cfg.get("tradfi") or {}
    if not tf.get("enabled"):
        return {"status": "nonaktif"}
    data_dir = data_dir or DATA_DIR
    up = data_dir / "tradfi_universe.json"
    if not up.exists():
        return {"status": "belum ada data"}
    names = json.loads(up.read_text(encoding="utf-8"))
    keys = [n.replace(":", "_").replace("/", "_") for n in names]
    close, fund, skipped = load_panel(keys, tf.get("min_history_days", 180), data_dir)
    if close.shape[1] < 4:
        return {"status": "data kurang", "detail": f"hanya {close.shape[1]} aset punya riwayat cukup", "skipped": skipped}
    c2 = dict(cfg)
    c2.update({"trend_grid": tf["trend_grid"], "fee_taker_bps": tf["fee_taker_bps"],
               "slippage_bps": tf["slippage_bps"], "extra_trials": 0, "paper": tf["paper"]})
    bench = tf.get("bench")
    trend, _ = run_trend(c2, close, fund, bench)
    paper = run_paper(c2, close, fund)
    pre = f"{tf.get('dex', 'xyz')}_"
    for g in (trend.get("gates") or []):
        g["text"] = g["text"].replace(pre, "")
    for r in (paper.get("signals") or []):
        r["coin"] = r["coin"].replace(pre, "")
    return {"status": "ok", "universe": [c.replace(pre, "") for c in close.columns],
            "coverage": {"start": close.index[0].strftime("%Y-%m-%d"), "end": close.index[-1].strftime("%Y-%m-%d"), "days": int(len(close))},
            "bench": (bench or "").replace(pre, ""), "trend": trend, "paper": paper,
            "skipped": {k.replace(pre, ""): v for k, v in skipped.items()},
            "costs": {"fee_bps": tf["fee_taker_bps"], "slip_bps": tf["slippage_bps"]},
            "note": "Uji terpisah dari crypto: semua pasar dex yang punya riwayat cukup (tanpa dipilih manual), riwayat pendek, biaya HIP-3 lebih tinggi. Indikatif, bukan bukti."}


def _tradfi_close(cfg, data_dir=None):
    tf = cfg.get("tradfi") or {}
    data_dir = data_dir or DATA_DIR
    up = data_dir / "tradfi_universe.json"
    if not tf.get("enabled") or not up.exists():
        return None
    keys = [n.replace(":", "_").replace("/", "_") for n in json.loads(up.read_text(encoding="utf-8"))]
    close, _, _ = load_panel(keys, tf.get("min_history_days", 180), data_dir)
    return close if not close.empty else None


# ---------- utama ----------
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def build(cfg, data_dir=None):
    close, fund, skipped = load_panel(cfg["coins"], cfg["min_history_days"], data_dir)
    meta_path = (data_dir or DATA_DIR) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    out = {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "lock_date": cfg.get("lock_date"), "mode": "terkunci" if cfg.get("lock_date") else "eksplorasi",
           "fetch": meta, "skipped": skipped}
    if close.empty:
        out.update({"status": "belum ada data", "universe": []})
        return out
    out.update({"status": "ok", "universe": list(close.columns),
                "coverage": {"start": close.index[0].strftime("%Y-%m-%d"), "end": close.index[-1].strftime("%Y-%m-%d"), "days": int(len(close))}})
    out["trend"], _ = run_trend(cfg, close, fund)
    out["paper"] = run_paper(cfg, close, fund)
    if cfg.get("paper_alt"):
        out["paper_alt"] = run_paper(cfg, close, fund, cfg["paper_alt"])
    out["factor"] = run_factor(cfg, close, fund)
    out["funding"] = run_funding(cfg, close, fund, load_lighter_daily(list(close.columns), data_dir))
    out["tradfi"] = run_tradfi(cfg, data_dir)
    try:
        import hypotheses
        out["hypotheses"] = hypotheses.run(cfg, close, _tradfi_close(cfg, data_dir), data_dir, None, half_life)
    except Exception as e:  # noqa: BLE001
        out["hypotheses"] = {"status": "galat", "detail": str(e)[:200]}
    try:
        from v2 import run as v2run
        out["v2"] = v2run.run(cfg, data_dir, _tradfi_close(cfg, data_dir))
    except Exception as e:  # noqa: BLE001
        out["v2"] = {"status": "galat", "detail": repr(e)[:300]}
    return out


def main():
    cfg = load_config()
    out = clean(build(cfg))
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("ditulis:", OUT_FILE, "| status:", out.get("status"), "| mode:", out.get("mode"))


if __name__ == "__main__":
    main()
