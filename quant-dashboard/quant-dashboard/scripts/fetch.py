"""Ambil data publik (tanpa API key) dan simpan sebagai CSV di data/.

- Hyperliquid: candle harian dan riwayat funding per jam (wajib).
- Bybit: riwayat funding (opsional; bila diblokir dari runner, dilewati dan dicatat).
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
BYBIT = "https://api.bybit.com/v5/market/funding/history"
S = requests.Session()
S.headers["User-Agent"] = "quant-dashboard/1.0"
DAY = 86_400_000


def now_ms():
    return int(time.time() * 1000)


def post(body, tries=4):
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


def fetch_candles(coin):
    path = DATA_DIR / f"candles_{coin}_1d.csv"
    last = last_value(path, "t")
    start = (last - 3 * DAY) if last else 0
    d = post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": start, "endTime": now_ms()}})
    if not d:
        raise RuntimeError("tidak ada candle (nama koin salah?)")
    df = pd.DataFrame([{"t": int(x["t"]), "o": float(x["o"]), "h": float(x["h"]),
                        "l": float(x["l"]), "c": float(x["c"]), "v": float(x["v"])} for x in d])
    return len(merge_save(path, df, "t"))


def fetch_hl_funding(coin, backfill_days):
    path = DATA_DIR / f"funding_hl_{coin}.csv"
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
        time.sleep(0.4)
    if rows:
        return len(merge_save(path, pd.DataFrame(rows), "time"))
    return len(pd.read_csv(path)) if path.exists() else 0


def fetch_bybit_funding(coin, symbol, days):
    start = now_ms() - days * DAY
    cur_end = now_ms()
    rows = []
    while True:
        r = S.get(BYBIT, params={"category": "linear", "symbol": symbol, "startTime": start,
                                 "endTime": cur_end, "limit": 200}, timeout=30)
        r.raise_for_status()
        j = r.json()
        if j.get("retCode") != 0:
            raise RuntimeError(f"Bybit: {j.get('retMsg')}")
        lst = j["result"]["list"]
        if not lst:
            break
        rows += [{"time": int(x["fundingRateTimestamp"]), "rate": float(x["fundingRate"])} for x in lst]
        oldest = min(int(x["fundingRateTimestamp"]) for x in lst)
        if len(lst) < 200 or oldest <= start:
            break
        cur_end = oldest - 1
        time.sleep(0.2)
    if not rows:
        raise RuntimeError("tidak ada data funding")
    return len(merge_save(DATA_DIR / f"funding_bybit_{coin}.csv", pd.DataFrame(rows), "time"))


def main():
    cfg = load_config()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "hl_ok": [], "hl_errors": {}, "bybit_ok": [], "bybit_errors": {}}
    for coin in cfg["coins"]:
        try:
            fetch_candles(coin)
            fetch_hl_funding(coin, cfg["funding_backfill_days"])
            meta["hl_ok"].append(coin)
        except Exception as e:  # noqa: BLE001
            meta["hl_errors"][coin] = str(e)[:200]
        time.sleep(0.3)
    smap = cfg.get("bybit_symbol_map", {})
    for coin in meta["hl_ok"]:
        try:
            fetch_bybit_funding(coin, smap.get(coin, f"{coin}USDT"), cfg["bybit_days"])
            meta["bybit_ok"].append(coin)
        except Exception as e:  # noqa: BLE001
            meta["bybit_errors"][coin] = str(e)[:200]
            if len(meta["bybit_errors"]) >= 3 and not meta["bybit_ok"]:
                meta["bybit_errors"]["_dihentikan"] = "3 gagal beruntun tanpa satu pun berhasil; Bybit dilewati"
                break
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Hyperliquid OK: {len(meta['hl_ok'])}/{len(cfg['coins'])}, Bybit OK: {len(meta['bybit_ok'])}")
    if not meta["hl_ok"]:
        print("Semua koin Hyperliquid gagal:", meta["hl_errors"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
