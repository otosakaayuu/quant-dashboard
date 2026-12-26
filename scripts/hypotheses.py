"""Papan hipotesis: ide tambahan yang diuji MAJU saja.

Aturan (supaya "siapa tau" tidak menipu diri sendiri):
- Konfigurasi dikunci otomatis pada hari pertama dijalankan (data/hyp_state.json, ikut ter-commit).
- Bila parameter berubah, itu dihitung sebagai hipotesis BARU (jumlah percobaan K naik, jam uji maju mulai dari nol).
- Penilaian hanya dari data sejak tanggal kunci. Data sebelumnya hanya dipakai untuk memilih pasangan (pairs) sekali.
- Ambang lulus dinaikkan mengikuti K (koreksi Bonferroni satu sisi pada batas bawah Sharpe).
"""
import datetime as dt
import hashlib
import json
import math
import os
from statistics import NormalDist

import numpy as np
import pandas as pd

from common import DATA_DIR


def _hash(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _load_state(dd):
    p = dd / "hyp_state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_state(dd, st):
    dd.mkdir(parents=True, exist_ok=True)
    (dd / "hyp_state.json").write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")


def lock_entry(state, hid, params, universe_desc, today):
    """Kunci hipotesis. Mengembalikan (entry, baru?)."""
    h = _hash({"params": params, "u": universe_desc})
    e = state.get(hid)
    if e is not None and e.get("hash") == h:
        return e, False
    hist = list((e or {}).get("history", [])) + [{"hash": h, "locked": today}]
    e = {"hash": h, "locked": today, "history": hist, "pairs": None}
    state[hid] = e
    return e, True


def k_total(state):
    return max(1, sum(len(e.get("history", [])) for e in state.values()))


def z_for_k(k, alpha=0.05):
    return NormalDist().inv_cdf(1 - alpha / max(1, k))


# ---------- pairs ----------
def choose_pairs(close, lock, p, half_life):
    form = close[close.index < pd.Timestamp(lock)].tail(p["form_days"])
    form = form.dropna(axis=1, thresh=int(p["form_days"] * 0.8))
    if form.shape[0] < 120 or form.shape[1] < 2:
        return []
    lp = np.log(form)
    corr = lp.diff().corr()
    cols = list(form.columns)
    cands = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            c = corr.loc[a, b]
            if not np.isfinite(c):
                continue
            m = lp[[a, b]].dropna()
            if len(m) < 100:
                continue
            x, y = m[b].values, m[a].values
            xc = x - x.mean()
            den = float((xc ** 2).sum())
            if den <= 0:
                continue
            beta = float((xc * (y - y.mean())).sum() / den)
            if beta <= 0:
                continue
            hl = half_life(pd.Series(y - beta * x, index=m.index))
            if hl is None or hl < p["hl_min"] or hl > p["hl_max"]:
                continue
            cands.append((float(c), a, b, beta, float(hl)))
    cands.sort(reverse=True)
    used, out = set(), []
    for c, a, b, beta, hl in cands:
        if a in used or b in used:
            continue
        used |= {a, b}
        out.append({"a": a, "b": b, "beta": round(beta, 4), "corr": round(c, 3), "hl": round(hl, 1)})
        if len(out) >= p["n_pairs"]:
            break
    return out


def pair_pnl(close, pr, p):
    a, b, beta = pr["a"], pr["b"], pr["beta"]
    lp = np.log(close[[a, b]]).dropna()
    s = lp[a] - beta * lp[b]
    w = p["z_win"]
    z = (s - s.rolling(w).mean()) / s.rolling(w).std()
    r = np.exp(lp.diff()) - 1
    spread_ret = (r[a] - beta * r[b]) / (1 + beta)
    pos = np.zeros(len(z))
    cur, blocked = 0.0, False
    for i, zi in enumerate(z.values):
        if not np.isfinite(zi):
            cur, blocked = 0.0, False
            pos[i] = 0.0
            continue
        if cur == 0.0:
            if blocked and abs(zi) < p["z_in"]:
                blocked = False
            if not blocked:
                if zi <= -p["z_in"]:
                    cur = 1.0
                elif zi >= p["z_in"]:
                    cur = -1.0
        else:
            if abs(zi) >= p["z_stop"]:
                cur, blocked = 0.0, True
            elif abs(zi) <= p["z_out"]:
                cur = 0.0
        pos[i] = cur
    held = pd.Series(pos, index=z.index).shift(1).fillna(0.0)  # sinyal t-1 dipakai di t
    turn = held.diff().abs().fillna(0.0)
    pnl = held * spread_ret.reindex(z.index) - turn * p["cost_bps"] / 1e4
    return pnl.dropna()


def pairs_daily(close, pairs, p):
    if not pairs:
        return pd.Series(dtype=float)
    df = pd.concat([pair_pnl(close, pr, p).rename(f"{pr['a']}/{pr['b']}") for pr in pairs], axis=1)
    return df.fillna(0.0).mean(axis=1)  # modal dibagi rata antar pasangan


# ---------- lead-lag per jam ----------
def load_hourly(coins, data_dir):
    cur_hour = int(dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0).timestamp() * 1000)
    cols = {}
    for c in coins:
        p = data_dir / f"candles_{c}_1h.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = df[df["t"] < cur_hour]
        if len(df) < 300:
            continue
        s = pd.Series(df["c"].values, index=pd.DatetimeIndex(pd.to_datetime(df["t"], unit="ms")))
        cols[c] = s[~s.index.duplicated(keep="last")]
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def leadlag_daily(h, p):
    lead = p["leader"]
    if lead not in h.columns or h.shape[1] < 4:
        return pd.Series(dtype=float)
    rb = h[lead].pct_change()
    z = rb / rb.rolling(p["z_win"]).std()
    sig = pd.Series(np.where(z > p["z_in"], 1.0, np.where(z < -p["z_in"], -1.0, 0.0)), index=z.index)
    alts = h.drop(columns=[lead]).pct_change().mean(axis=1)
    held = sig.shift(1).fillna(0.0)  # keputusan di akhir jam t, ditahan selama jam t+1
    turn = held.diff().abs().fillna(0.0)
    pnl = held * alts - turn * p["cost_bps"] / 1e4
    return pnl.dropna().resample("D").sum()


# ---------- ringkasan ----------
def summarize(daily, lock, z, min_days, ann):
    f = daily[daily.index >= pd.Timestamp(lock)]
    n = int(len(f))
    if n < 2:
        return {"n_fwd": n, "ret_fwd": None, "sharpe_fwd": None, "se": None, "lower": None}
    sd = float(f.std(ddof=1))
    sr = float(f.mean() / sd * math.sqrt(365)) if sd > 0 else None
    out = {"n_fwd": n, "ret_fwd": round(float((1 + f).prod() - 1), 4), "sharpe_fwd": None, "se": None, "lower": None}
    if sr is not None and n >= 20:
        se = math.sqrt((1 + 0.5 * sr * sr) / (n / 365))
        out.update({"sharpe_fwd": round(sr, 2), "se": round(se, 2), "lower": round(sr - z * se, 2)})
    return out


def run(cfg, close, tradfi_close, data_dir=None, today=None, half_life=None):
    hc = cfg.get("hypotheses") or {}
    if not hc.get("enabled"):
        return {"status": "nonaktif"}
    dd = data_dir or DATA_DIR
    today = today or os.environ.get("HYP_TODAY") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    state = _load_state(dd)
    specs = []
    if hc.get("pairs_crypto", {}).get("enabled") and close is not None and not close.empty:
        specs.append(("P2", "Pairs altcoin", "Dua koin yang biasanya bergerak bersama; bila jaraknya melebar, taruhan jarak kembali menyempit.",
                      hc["pairs_crypto"], "crypto:" + ",".join(cfg["coins"]), "pairs", close))
    if hc.get("pairs_tradfi", {}).get("enabled") and tradfi_close is not None and not tradfi_close.empty:
        specs.append(("P1", "Pairs TradFi (trade.xyz)", "Ide yang sama pada saham, indeks, FX, komoditas di trade.xyz.",
                      hc["pairs_tradfi"], "tradfi:" + str((cfg.get("tradfi") or {}).get("dex", "xyz")), "pairs", tradfi_close))
    if hc.get("leadlag", {}).get("enabled"):
        specs.append(("L1", "Lead-lag BTC → alt (per jam)", "Setelah BTC bergerak tajam dalam satu jam, apakah koin lain menyusul di jam berikutnya?",
                      hc["leadlag"], "hourly:" + ",".join(cfg["coins"]), "leadlag", None))
    new_flags = {}
    for hid, name, idea, params, udesc, kind, _ in specs:
        _, new_flags[hid] = lock_entry(state, hid, params, udesc, today)
    K = k_total(state)
    z = z_for_k(K)
    hourly = None
    items = []
    for hid, name, idea, params, udesc, kind, panel in specs:
        e = state[hid]
        item = {"id": hid, "name": name, "idea": idea, "locked": e["locked"], "revisions": len(e["history"]),
                "params": params, "status": "menunggu", "detail": ""}
        try:
            if kind == "pairs":
                if e.get("pairs") is None:
                    e["pairs"] = choose_pairs(panel, e["locked"], params, half_life)
                item["pairs"] = e["pairs"]
                if not e["pairs"]:
                    item["detail"] = "Tidak ada pasangan yang memenuhi syarat saat dikunci."
                    daily = pd.Series(dtype=float)
                else:
                    daily = pairs_daily(panel, e["pairs"], params)
                item["universe"] = f"{panel.shape[1]} aset, {len(e['pairs'])} pasangan"
            else:
                if hourly is None:
                    hourly = load_hourly(cfg["coins"], dd)
                daily = leadlag_daily(hourly, params) if not hourly.empty else pd.Series(dtype=float)
                item["universe"] = f"{hourly.shape[1]} koin per jam" if not hourly.empty else "data per jam belum cukup"
            item.update(summarize(daily, e["locked"], z, hc.get("min_days_gate", 90), 365))
            mind = hc.get("min_days_gate", 90)
            if item.get("n_fwd", 0) >= mind and item.get("lower") is not None:
                need = round(z * item["se"], 2)
                item["needed"] = need
                if item["lower"] > 0:
                    item["status"] = "lulus"
                elif item["sharpe_fwd"] + need < 0:
                    item["status"] = "gagal"
                    item["detail"] = "Sharpe maju jelas negatif."
                else:
                    item["detail"] = f"Belum cukup bukti: butuh Sharpe maju ≥ {need} pada {item['n_fwd']} hari."
            elif item.get("n_fwd", 0) < mind:
                item["detail"] = f"Uji maju {item.get('n_fwd', 0)} dari {mind} hari."
        except Exception as ex:  # noqa: BLE001
            item["detail"] = f"galat: {str(ex)[:120]}"
        items.append(item)
    _save_state(dd, state)
    return {"status": "ok", "k_total": K, "z": round(z, 2), "min_days": hc.get("min_days_gate", 90), "items": items,
            "note": ("Dikunci otomatis saat pertama dijalankan. Hanya data sejak tanggal kunci yang dinilai. "
                     "Lulus bila batas bawah Sharpe (Sharpe − z×galat baku, z naik mengikuti jumlah percobaan K) positif setelah ≥ "
                     f"{hc.get('min_days_gate', 90)} hari. Funding tidak dihitung pada pairs. Indikatif, bukan bukti.")}
