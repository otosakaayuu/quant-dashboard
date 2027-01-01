"""Ambil data publik (tanpa API key) dan simpan sebagai CSV di data/.

- Hyperliquid: candle harian dan riwayat funding per jam (wajib).
- TradFi (opsional): semua pasar dex HIP-3 (trade.xyz), candle + funding.
- Lighter: riwayat funding per jam + snapshot funding beberapa venue (opsional; bila gagal, dilewati dan dicatat).
Skrip ini BELUM diuji ke server asli saat dibuat. Cocokkan format dengan dokumentasi resmi bila ada error.
"""
import datetime as dt
import json
import sys
import time

import pandas as pd
import requests

from common import DATA_DIR, load_config

HL = "https://api.hyperliquid.xyz/info"
LIGHTER = "https://mainnet.zklighter.elliot.ai"
S = requests.Session()
S.headers["User-Agent"] = "quant-dashboard/1.0"
DAY = 86_400_000


def now_ms():
    return int(time.time() * 1000)


def post(body, tries=5):
    last = None
    for k in range(tries):
        try:
            r = S.post(HL, json=body, timeout=30)
            if r.status_code == 429:
                last = RuntimeError("429 terlalu banyak permintaan")
                time.sleep(5 * (k + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (k + 1))
    raise last


def merge_save(path, new_df, key):
    if path.exists():
        old = pd.read_csv(path)
        new_df = pd.concat([old, new_df], ignore_index=True)
    new_df = new_df.drop_duplicates(key, keep="last").sort_values(key)
    new_df.to_csv(path, index=False)
    return new_df


def last_value(path, col):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return int(df[col].max()) if len(df) else None


def fetch_candles(coin, key=None):
    path = DATA_DIR / f"candles_{key or coin}_1d.csv"
    last = last_value(path, "t")
    start = (last - 3 * DAY) if last else 0
    d = post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": start, "endTime": now_ms()}})
    if not d:
        raise RuntimeError("tidak ada candle (nama koin salah?)")
    df = pd.DataFrame([{"t": int(x["t"]), "o": float(x["o"]), "h": float(x["h"]),
                        "l": float(x["l"]), "c": float(x["c"]), "v": float(x["v"])} for x in d])
    return len(merge_save(path, df, "t"))


def fetch_candles_1h(coin):
    """Candle per jam (maks 5.000 terakhir per permintaan); riwayat menumpuk di CSV dari hari ke hari."""
    path = DATA_DIR / f"candles_{coin}_1h.csv"
    last = last_value(path, "t")
    start = (last - 3 * 3_600_000) if last else now_ms() - 5000 * 3_600_000
    d = post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start, "endTime": now_ms()}})
    if not d:
        raise RuntimeError("tidak ada candle per jam")
    df = pd.DataFrame([{"t": int(x["t"]), "o": float(x["o"]), "h": float(x["h"]),
                        "l": float(x["l"]), "c": float(x["c"]), "v": float(x["v"])} for x in d])
    return len(merge_save(path, df, "t"))


def fetch_hl_funding(coin, backfill_days, key=None, pause=0.4):
    path = DATA_DIR / f"funding_hl_{key or coin}.csv"
    last = last_value(path, "time")
    cur = (last + 1) if last else now_ms() - backfill_days * DAY
    end = now_ms()
    rows = []
    while cur < end:
        d = post({"type": "fundingHistory", "coin": coin, "startTime": cur, "endTime": end})
        if not d:
            break
        rows += [{"time": int(x["time"]), "rate": float(x["fundingRate"])} for x in d]
        newest = int(d[-1]["time"])
        if len(d) < 500 or newest <= cur:
            break
        cur = newest + 1
        time.sleep(pause)
    if rows:
        return len(merge_save(path, pd.DataFrame(rows), "time"))
    return len(pd.read_csv(path)) if path.exists() else 0


def sanitize(name):
    return name.replace(":", "_").replace("/", "_")


def hip3_markets(dex):
    """Daftar pasar dex HIP-3 (mis. trade.xyz = 'xyz'). Nama berformat 'xyz:TSLA'."""
    d = post({"type": "meta", "dex": dex})
    out = []
    for u in d.get("universe", []):
        if u.get("isDelisted"):
            continue
        n = str(u["name"])
        out.append(n if ":" in n else f"{dex}:{n}")
    if not out:
        raise RuntimeError("daftar pasar dex kosong / format beda: " + json.dumps(d)[:200])
    return out


def lighter_markets():
    r = S.get(LIGHTER + "/api/v1/orderBooks", params={"filter": "perp"}, timeout=30)
    r.raise_for_status()
    j = r.json()
    lst = j.get("order_books") or j.get("orderBooks") or []
    out = {}
    for x in lst:
        if x.get("market_type", "perp") == "perp" and "symbol" in x and "market_id" in x:
            out[str(x["symbol"]).upper()] = int(x["market_id"])
    if not out:
        raise RuntimeError("daftar market Lighter kosong / format beda: " + json.dumps(j)[:200])
    return out


def fetch_lighter_funding(coin, market_id, days, meta):
    path = DATA_DIR / f"funding_lighter_{coin}.csv"
    last = last_value(path, "time")
    end = now_ms()
    start = (last + 1) if last else end - days * DAY
    hours = int((end - start) / 3_600_000) + 2
    r = S.get(LIGHTER + "/api/v1/fundings", params={"market_id": market_id, "resolution": "1h",
              "start_timestamp": start, "end_timestamp": end, "count_back": hours}, timeout=30)
    r.raise_for_status()
    j = r.json()
    lst = j.get("fundings") or []
    if not lst:
        raise RuntimeError("tidak ada data funding: " + json.dumps(j)[:150])
    meta.setdefault("lighter_sample", lst[0])
    rows = []
    for x in lst:
        ts = int(x["timestamp"])
        if ts < 100_000_000_000:  # detik -> milidetik
            ts *= 1000
        rows.append({"time": ts, "rate": float(x["rate"]), "direction": str(x.get("direction", ""))})
    return len(merge_save(path, pd.DataFrame(rows), "time"))


def snapshot_funding(coins):
    """Simpan funding SAAT INI dari beberapa venue (endpoint Lighter menyajikan beberapa venue sekaligus)."""
    r = S.get(LIGHTER + "/api/v1/funding-rates", timeout=30)
    r.raise_for_status()
    lst = r.json().get("funding_rates") or []
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    keep = set(coins)
    rows = [{"time": now, "exchange": x["exchange"], "symbol": x["symbol"], "rate": x["rate"]}
            for x in lst if str(x.get("symbol", "")).upper().replace("USDT", "") in keep]
    if not rows:
        raise RuntimeError("snapshot kosong")
    path = DATA_DIR / "snap_funding.csv"
    df = pd.DataFrame(rows)
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)
    return len(rows)



def _utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def fetch_universe_ctx(n_keep, n_snap):
    """Daftar perp Hyperliquid menurut volume 24 jam + snapshot funding/OI/harga saat ini (menumpuk di snap_ctx.csv)."""
    d = post({"type": "metaAndAssetCtxs"})
    meta, ctxs = d[0], d[1]
    rows = []
    for u, c in zip(meta["universe"], ctxs):
        if u.get("isDelisted"):
            continue
        try:
            vol = float(c.get("dayNtlVlm") or 0)
        except (TypeError, ValueError):
            vol = 0.0
        rows.append({"coin": str(u["name"]), "vol": vol, "funding": c.get("funding"), "oi": c.get("openInterest"),
                     "mark": c.get("markPx"), "oracle": c.get("oraclePx"), "mid": c.get("midPx"), "premium": c.get("premium")})
    if not rows:
        raise RuntimeError("metaAndAssetCtxs kosong / format beda")
    rows.sort(key=lambda r: -r["vol"])
    names = [r["coin"] for r in rows[:n_keep]]
    (DATA_DIR / "universe_candidates.json").write_text(json.dumps(names), encoding="utf-8")
    snap = pd.DataFrame(rows[:n_snap])
    snap.insert(0, "time", _utc_now())
    path = DATA_DIR / "snap_ctx.csv"
    if path.exists():
        snap = pd.concat([pd.read_csv(path), snap], ignore_index=True)
    snap.to_csv(path, index=False)
    return names


def snapshot_spot(top=150):
    """Snapshot harga pasar spot Hyperliquid (untuk menghitung basis spot-perp setelah data menumpuk). Format belum diverifikasi."""
    d = post({"type": "spotMetaAndAssetCtxs"})
    meta, ctxs = d[0], d[1]
    tok = {int(t["index"]): str(t["name"]) for t in meta["tokens"]}
    rows = []
    for u, c in zip(meta["universe"], ctxs):
        b, q = u["tokens"][0], u["tokens"][1]
        try:
            vol = float(c.get("dayNtlVlm") or 0)
        except (TypeError, ValueError):
            vol = 0.0
        rows.append({"pair": str(u["name"]), "base": tok.get(int(b)), "quote": tok.get(int(q)), "mark": c.get("markPx"), "mid": c.get("midPx"), "vol": vol})
    rows = [r for r in rows if r["quote"] == "USDC" and r["vol"] > 0]
    rows.sort(key=lambda r: -r["vol"])
    if not rows:
        raise RuntimeError("snapshot spot kosong")
    df = pd.DataFrame(rows[:top])
    df.insert(0, "time", _utc_now())
    path = DATA_DIR / "snap_spot.csv"
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)
    return len(rows[:top])


def main():
    cfg = load_config()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "hl_ok": [], "hl_errors": {}, "lighter_ok": [], "lighter_errors": {}}
    for coin in cfg["coins"]:
        try:
            fetch_candles(coin)
            fetch_hl_funding(coin, cfg["funding_backfill_days"])
            meta["hl_ok"].append(coin)
        except Exception as e:  # noqa: BLE001
            meta["hl_errors"][coin] = str(e)[:200]
        time.sleep(0.3)
    meta["h1_ok"], meta["h1_errors"] = [], {}
    if (cfg.get("hypotheses") or {}).get("leadlag", {}).get("enabled"):
        for coin in meta["hl_ok"]:
            try:
                fetch_candles_1h(coin)
                meta["h1_ok"].append(coin)
            except Exception as e:  # noqa: BLE001
                meta["h1_errors"][coin] = str(e)[:160]
            time.sleep(0.3)
    v2 = cfg.get("v2") or {}
    meta["v2_errors"] = {}
    if v2.get("enabled"):
        try:
            cands = fetch_universe_ctx(v2["n_universe"] + 20, v2["n_universe"] + 20)
            meta["v2_candidates"] = len(cands)
            try:  # koin universe beku tetap diambil walau turun dari daftar kandidat volume
                frozen = json.loads((DATA_DIR / "v2_state.json").read_text(encoding="utf-8")).get("_universe", {}).get("coins", [])
            except Exception:  # noqa: BLE001
                frozen = []
            for coin in list(dict.fromkeys(list(cands) + list(frozen))):
                try:
                    if coin not in meta["hl_ok"]:
                        fetch_candles(coin)
                        fetch_hl_funding(coin, v2["funding_backfill_days"], None, 1.0)
                        meta["hl_ok"].append(coin)
                    if coin not in meta["h1_ok"]:
                        fetch_candles_1h(coin)
                        meta["h1_ok"].append(coin)
                except Exception as e:  # noqa: BLE001
                    meta["v2_errors"][coin] = str(e)[:160]
                time.sleep(0.3)
        except Exception as e:  # noqa: BLE001
            meta["v2_errors"]["_universe"] = str(e)[:200]
        try:
            meta["spot_rows"] = snapshot_spot()
        except Exception as e:  # noqa: BLE001
            meta["v2_errors"]["_spot"] = str(e)[:200]
    tf = cfg.get("tradfi") or {}
    meta["tradfi_ok"], meta["tradfi_errors"] = [], {}
    if tf.get("enabled"):
        try:
            names = [n for n in hip3_markets(tf["dex"]) if n not in tf.get("exclude", [])]
            (DATA_DIR / "tradfi_universe.json").write_text(json.dumps(names), encoding="utf-8")
            for n in names:
                key = sanitize(n)
                try:
                    fetch_candles(n, key)
                    try:
                        fetch_hl_funding(n, 400, key)
                    except Exception:  # noqa: BLE001  funding opsional untuk TradFi
                        pass
                    meta["tradfi_ok"].append(key)
                except Exception as e:  # noqa: BLE001
                    meta["tradfi_errors"][n] = str(e)[:160]
                time.sleep(0.3)
        except Exception as e:  # noqa: BLE001
            meta["tradfi_errors"]["_daftar"] = str(e)[:200]
    try:
        markets = lighter_markets()
        smap = cfg.get("lighter_symbol_map", {})
        for coin in meta["hl_ok"]:
            sym = smap.get(coin, coin).upper()
            if sym not in markets:
                meta["lighter_errors"][coin] = "tidak ada di Lighter"
                continue
            try:
                fetch_lighter_funding(coin, markets[sym], cfg["lighter_days"], meta)
                meta["lighter_ok"].append(coin)
            except Exception as e:  # noqa: BLE001
                meta["lighter_errors"][coin] = str(e)[:200]
                if len(meta["lighter_errors"]) >= 3 and not meta["lighter_ok"]:
                    meta["lighter_errors"]["_dihentikan"] = "3 gagal beruntun; Lighter dilewati"
                    break
            time.sleep(0.3)
    except Exception as e:  # noqa: BLE001
        meta["lighter_errors"]["_daftar_market"] = str(e)[:200]
    try:
        meta["snapshot_rows"] = snapshot_funding(cfg["coins"])
    except Exception as e:  # noqa: BLE001
        meta["lighter_errors"]["_snapshot"] = str(e)[:200]
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Hyperliquid OK: {len(meta['hl_ok'])}/{len(cfg['coins'])}, Lighter OK: {len(meta['lighter_ok'])}, TradFi OK: {len(meta['tradfi_ok'])}")
    if not meta["hl_ok"]:
        print("Semua koin Hyperliquid gagal:", meta["hl_errors"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
