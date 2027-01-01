"""Orkestrator v2: kunci otomatis, universe dibekukan, evaluasi mundur (backtest tanpa penyetelan) dan maju."""
import datetime as dt
import json
import math
import os

import numpy as np
import pandas as pd

import hypotheses
from common import DATA_DIR

from . import carry, core, data as D, factors, statarb, trend

PORT_IDS = ["T_LS", "SA_H", "SA_D", "SA_TF", "F_COMP", "C_FUND"]
HAIR = 0.5


def _load_state(dd):
    p = dd / "v2_state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_state(dd, st):
    dd.mkdir(parents=True, exist_ok=True)
    (dd / "v2_state.json").write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")


def freeze_universe(state, cand, close_all, n, min_days, today):
    key = {"n": n, "min_days": min_days}
    u = state.get("_universe")
    if u and u.get("key") == key and len(u.get("coins", [])) >= 15:
        return [c for c in u["coins"] if c in close_all.columns], u
    coins = [c for c in cand if c in close_all.columns][:n]
    if len(coins) < 15:
        return coins, None
    u = {"key": key, "date": today, "coins": coins}
    state["_universe"] = u
    return coins, u


def _equity(rd, btc_ret):
    rd = rd.dropna()
    if len(rd) < 10:
        return None
    cum = (1 + rd).cumprod()
    b = btc_ret.reindex(rd.index).fillna(0.0)
    vs, vb = rd.std(), b.std()
    scaled = b * (vs / vb) if vb and vb > 0 else b * 0
    bm = (1 + scaled).cumprod()
    pick = list(range(0, len(rd), 7))
    if pick[-1] != len(rd) - 1:
        pick.append(len(rd) - 1)
    return {"dates": [rd.index[i].strftime("%Y-%m-%d") for i in pick],
            "strategy": [round(float(cum.iloc[i]), 4) for i in pick], "btc_matched": [round(float(bm.iloc[i]), 4) for i in pick]}


def _cost_sens(gross, turn, levels, hourly):
    out = []
    for c in levels:
        net = gross - turn * c / 1e4
        d = core.to_daily(net) if hourly else net
        out.append({"bps": c, "sharpe": round(core.sharpe(d), 2)})
    return out


def _item(iid, name, family, idea, params, universe, res, hourly, state, today, K, z, min_days, btc_close, levels, extra=None, ukey="", rebase=False):
    prev = state.get("v2:" + iid)
    e, is_new = hypotheses.lock_entry(state, "v2:" + iid, params, ("u:" + ukey) if ukey else universe, today)
    if is_new and rebase and prev and prev.get("history"):
        # migrasi satu kali: reset lama terjadi karena kunci universe berupa jumlah koin, bukan karena parameter berubah
        first = prev["history"][0]["locked"]
        e["locked"] = first
        e["history"] = [{"hash": e["hash"], "locked": first, "note": "dipulihkan ke kunci pertama (migrasi kunci universe)"}]
    net = res["net"]
    rd = core.to_daily(net) if hourly else net.copy()
    rd = rd.dropna()
    lock = pd.Timestamp(e["locked"])
    bt = rd[rd.index < lock]
    if len(bt) < 60:
        bt = rd
    st = core.stats(bt)
    d = core.dsr(bt, K)
    ab = core.alpha_beta(bt, btc_close.pct_change())
    reg = core.regimes(bt, btc_close)
    srv = st.get("sharpe", 0.0) or 0.0
    at = (ab or {}).get("alpha_t")
    if srv < 0.3:
        bts = "gagal"
    elif srv >= 0.7 and d is not None and d >= 0.95 and at is not None and at >= 2:
        bts = "lolos"
    else:
        bts = "samar"
    fwd = core.forward_eval(rd, e["locked"], z, min_days)
    gsr = round(core.sharpe(core.to_daily(res["gross"]) if hourly else res["gross"]), 2)
    td = res["turn"]
    tpd = float(td.sum() / max(1, (len(td) / 24 if hourly else len(td))))
    item = {"id": iid, "name": name, "family": family, "idea": idea, "params": params, "universe": universe if isinstance(universe, str) else "",
            "locked": e["locked"], "revisions": len(e["history"]), "bt": st, "bt_dsr": None if d is None else round(d, 3),
            "alpha": ab, "regime": reg, "bt_status": bts, "fwd": fwd, "status": fwd["status"], "sharpe_gross": gsr,
            "turnover_day": round(tpd, 2), "cost_sens": _cost_sens(res["gross"], res["turn"], levels, hourly),
            "days_needed": core.days_needed(srv, z, HAIR), "equity": _equity(rd, btc_close.pct_change())}
    if extra:
        item.update(extra)
    return item, rd


def _portfolio(rets):
    df = pd.DataFrame({k: v for k, v in rets.items() if v is not None}).sort_index()
    if df.shape[1] < 2:
        return None
    vol = df.expanding(min_periods=60).std().shift(1)
    inv = (1 / vol).replace([np.inf, -np.inf], np.nan)
    w = inv.where(df.notna())
    w = w.div(w.sum(axis=1), axis=0)
    port = (w * df).sum(axis=1, min_count=1).dropna()
    port = port[w.notna().sum(axis=1).reindex(port.index) >= 2]
    corr = df.corr(min_periods=40).round(2)
    return port, {"cols": list(corr.columns), "rows": [[None if pd.isna(x) else float(x) for x in r] for r in corr.values]}


def run(cfg, data_dir=None, tradfi_close=None, today=None):
    v = cfg.get("v2") or {}
    if not v.get("enabled"):
        return {"status": "nonaktif"}
    dd = data_dir or DATA_DIR
    today = today or os.environ.get("HYP_TODAY") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    state = _load_state(dd)
    cand = D.load_candidates(dd, cfg["coins"])
    frozen0 = list((state.get("_universe") or {}).get("coins", []))
    close_all, fund_all, skipped = D.load_daily(list(dict.fromkeys(cand + cfg["coins"] + frozen0)), dd, v["min_history_days"])
    if close_all.empty:
        return {"status": "data kurang", "detail": "Belum ada candle untuk universe v2."}
    coins, uni = freeze_universe(state, cand, close_all, v["n_universe"], v["min_history_days"], today)
    if uni is None:
        return {"status": "data kurang", "detail": f"Hanya {len(coins)} koin dengan riwayat ≥ {v['min_history_days']} hari (butuh ≥ 15). Jalankan lagi setelah fetch penuh."}
    close, fund = close_all[coins], fund_all[coins]
    btc = close_all["BTC"] if "BTC" in close_all.columns else close.iloc[:, 0]
    cost_c, target = v["cost_bps_crypto"], v["target_vol"]
    levels = [0.0, 1.5, 3.0, cost_c]
    min_days = v.get("min_days_gate", 90)
    items, rets = [], {}
    K = 8 + int(v.get("extra_trials", 0))  # 8 item bawaan; T_SC masuk lewat extra_trials
    z = core.z_for_k(K)
    import hashlib
    ukey = hashlib.sha1(",".join(sorted(uni["coins"])).encode()).hexdigest()[:12]
    rebase = "_mig1" not in state
    kw = dict(state=state, today=today, K=K, z=z, min_days=min_days, btc_close=btc, levels=levels, ukey=ukey, rebase=rebase)
    ffill = float(v.get("funding_fill", 0.0003))

    # --- trend ---
    tp = v["trend"]
    variants = (
        ("T_LO", "Trend ansambel (long-only)", True, "Sama, tapi hanya boleh beli: saat pasar turun posisinya kas."),
        ("T_LS", "Trend ansambel (long-short)", False, "Beli yang naik, jual yang turun; semua lookback dirata-ratakan."),
        ("T_SC", "Trend short bersyarat", "short_cond", "Jual koin hanya bila lookback 20/40/80/160 hari semuanya negatif dan BTC di bawah rata-rata 200 hari; selain itu kas. Aturan ditetapkan di muka, tanpa tuning."),
    )
    for iid, nm, lo, how in variants:
        res = trend.run(close, fund, tp, target, cost_c, lo, btc=btc, fund_fill=ffill)
        pos, npos = trend.positions(res["W"], close)
        prm = {**tp, "target": target, "long_only": lo} if iid != "T_SC" else {**tp, "target": target, "rule": "short_cond", "sc_ma": 200}
        it, rd = _item(iid, nm, "trend", how, prm, f"{close.shape[1]} koin harian", res, False, extra={"positions": pos, "n_pos": npos}, **kw)
        items.append(it)
        rets[iid] = rd

    # --- stat arb ---
    sp = v["statarb"]
    hc, fh = D.load_hourly(coins, dd)
    wh, rh = sp["hourly"]["win"], sp["hourly"]["refit"]
    if not hc.empty and len(hc) >= wh + 24 * 14:
        res = statarb.run(hc.pct_change(), fh, sp, wh, rh, target, cost_c, 8760, 720)
        it, rd = _item("SA_H", "Stat arb crypto (per jam)", "statarb",
                       "Buang faktor pasar dari return per jam (PCA), lalu taruhan sisa return kembali ke rata-rata (s-score, Avellaneda–Lee).",
                       {**sp, "freq": "1h"}, f"{hc.shape[1]} koin per jam", res, True,
                       extra={"positions": statarb.open_positions(res, hc.ffill().iloc[-1]), "diag": res["diag"]}, **kw)
        items.append(it)
        rets["SA_H"] = rd
    else:
        items.append({"id": "SA_H", "name": "Stat arb crypto (per jam)", "family": "statarb", "status": "menunggu", "bt_status": "data",
                      "detail": f"Data per jam baru {0 if hc.empty else len(hc)} jam; butuh ≥ {wh + 24 * 14}. Menumpuk otomatis tiap hari."})
    sd = sp["daily"]
    res = statarb.run(close.pct_change(), fund, sp, sd["win"], sd["refit"], target, cost_c, 365, 60)
    it, rd = _item("SA_D", "Stat arb crypto (harian)", "statarb", "Mesin yang sama pada candle harian (versi aslinya di paper).",
                   {**sp, "freq": "1d"}, f"{close.shape[1]} koin harian", res, False,
                   extra={"positions": statarb.open_positions(res, close.ffill().iloc[-1]), "diag": res["diag"]}, **kw)
    items.append(it)
    rets["SA_D"] = rd
    if tradfi_close is not None and not tradfi_close.empty and tradfi_close.shape[1] >= 15:
        tc = tradfi_close
        cost_t = v["cost_bps_tradfi"]
        res = statarb.run(tc.pct_change(), None, sp, sd["win"], sd["refit"], target, cost_t, 365, 60)
        kw2 = dict(kw)
        kw2["levels"] = [0.0, 3.0, 6.0, cost_t]
        kw2["ukey"] = "tradfi-xyz"  # komposisi aset bisa berubah; kunci tidak boleh ikut bergeser
        it, rd = _item("SA_TF", "Stat arb TradFi (harian)", "statarb", "Mesin yang sama pada saham, indeks, FX, komoditas di trade.xyz (biaya HIP-3 lebih tinggi).",
                       {**sp, "freq": "1d", "dex": "xyz"}, f"{tc.shape[1]} aset harian", res, False,
                       extra={"positions": statarb.open_positions(res, tc.ffill().iloc[-1]), "diag": res["diag"]}, **kw2)
        items.append(it)
        rets["SA_TF"] = rd
    else:
        items.append({"id": "SA_TF", "name": "Stat arb TradFi (harian)", "family": "statarb", "status": "menunggu", "bt_status": "data", "detail": "Data TradFi belum cukup."})

    # --- faktor ---
    fp = v["factor"]
    fres, ics = factors.run(close, fund, fp, target, cost_c)
    names = list(ics.keys())
    pv = [ics[n]["p"] if ics[n]["p"] is not None else 1.0 for n in names]
    bhp = factors.bh(pv, 0.10)
    comp = fres["composite"]
    sc = comp["score"].iloc[-1].dropna().sort_values()
    nside = max(1, len(sc) // 3)
    fpos = [{"coin": c, "side": "long", "weight": None} for c in sc.index[-nside:][::-1][:8]] + [{"coin": c, "side": "short", "weight": None} for c in sc.index[:nside][:8]]
    ic_rows = []
    for n_, ok in zip(names, bhp):
        dsr_ = None
        ic_rows.append({"factor": n_, **ics[n_], "bh_pass": bool(ok and (ics[n_]["ic"] or 0) > 0),
                        "sharpe": round(core.sharpe(fres[n_]["net"]), 2) if n_ in fres else None})
    it, rd = _item("F_COMP", "Multi-faktor lintas koin", "factor",
                   "Gabungan 4 faktor (momentum 60h, reversal 5h, volatilitas rendah, funding rendah) dengan arah ditetapkan di muka; long sepertiga atas, short sepertiga bawah.",
                   {**fp, "target": target}, f"{close.shape[1]} koin harian", comp, False, extra={"positions": fpos, "ic": ic_rows}, **kw)
    items.append(it)
    rets["F_COMP"] = rd

    # --- carry ---
    cp = v["carry"]
    cres = carry.run(fund, cp, cp["cost_bps"], coins[:cp["universe_top"]])
    kwc = dict(kw)
    kwc["levels"] = [0.0, 5.0, 10.0, cp["cost_bps"]]
    it, rd = _item("C_FUND", "Pemanen carry funding", "carry",
                   "Short perp + beli spot pada K koin dengan funding rata-rata 7 hari tertinggi, menerima funding. Batas atas: basis dan ketersediaan spot tidak dimodelkan.",
                   cp, f"{min(len(coins), cp['universe_top'])} koin teratas", cres, False,
                   extra={"positions": carry.picks(cres["W"]), "caveat": "Return per nilai posisi; modal nyata ±1–2× (spot + margin). Basis spot–perp tidak dimodelkan."}, **kwc)
    items.append(it)
    rets["C_FUND"] = rd

    # --- portofolio ---
    pr = _portfolio({k: rets.get(k) for k in PORT_IDS})
    if pr is not None:
        port, corr = pr
        e, _ = hypotheses.lock_entry(state, "v2:PORT", {"ids": PORT_IDS}, "gabungan", today)
        lock = pd.Timestamp(e["locked"])
        bt = port[port.index < lock]
        bt = bt if len(bt) >= 60 else port
        st = core.stats(bt)
        d = core.dsr(bt, K)
        ab = core.alpha_beta(bt, btc.pct_change())
        fwd = core.forward_eval(port, e["locked"], z, min_days)
        items.append({"id": "PORT", "name": "Portofolio gabungan (risiko sama)", "family": "portfolio",
                      "idea": "Semua strategi utama digabung dengan bobot 1/volatilitas (varian long-only trend tidak ikut agar tidak ganda).",
                      "params": {"ids": PORT_IDS}, "universe": "gabungan", "locked": e["locked"], "revisions": len(e["history"]), "bt": st,
                      "bt_dsr": None if d is None else round(d, 3), "alpha": ab, "regime": core.regimes(bt, btc), "bt_status": "samar",
                      "fwd": fwd, "status": fwd["status"], "days_needed": core.days_needed(st.get("sharpe", 0), z, HAIR),
                      "equity": _equity(port, btc.pct_change()), "corr": corr})
        p = items[-1]
        s_ = p["bt"].get("sharpe", 0) or 0
        p["bt_status"] = "gagal" if s_ < 0.3 else ("lolos" if (s_ >= 0.7 and (d or 0) >= 0.95 and (ab or {}).get("alpha_t", 0) >= 2) else "samar")
    state.setdefault("_mig1", today)
    _save_state(dd, state)
    return {"status": "ok", "k": K, "z": round(z, 2), "min_days": min_days, "lock": uni["date"], "universe": coins, "universe_date": uni["date"],
            "items": items, "collection": D.collection_status(dd, coins), "skipped": skipped,
            "note": ("Semua parameter berasal dari literatur dan dikunci sebelum hasil dilihat (tidak ada penyetelan). Backtest memakai riwayat sebelum tanggal kunci, "
                     "uji maju memakai data sejak tanggal kunci. Universe dibekukan dari volume saat pertama kali dijalankan (ada bias bertahan hidup). "
                     "Desain strategi dipilih setelah melihat kegagalan v1, jadi jumlah percobaan ditambah extra_trials. Indikatif, bukan bukti.")}
