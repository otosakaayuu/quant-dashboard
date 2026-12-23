"""Buat data SINTETIS (bukan pasar nyata) untuk mencoba pipeline tanpa internet.
Pakai: DATA_DIR=data_demo OUT_FILE=docs_demo/data.json python scripts/demo_data.py && python scripts/analyze.py
Jangan commit hasilnya ke repo asli."""
import json
import time

import numpy as np
import pandas as pd

from common import DATA_DIR, load_config

DAY = 86_400_000


def main(days=900, seed=7):
    cfg = load_config()
    rng = np.random.default_rng(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    end = (int(time.time() * 1000) // DAY) * DAY  # awal hari ini UTC
    ts = [end - (days - i) * DAY for i in range(days + 1)]  # hari terakhir = hari ini (belum selesai)
    market = rng.normal(0, 0.02, len(ts))
    meta = {"fetched_at": "demo", "hl_ok": [], "hl_errors": {}, "bybit_ok": [], "bybit_errors": {"demo": "data sintetis"}}
    for i, c in enumerate(cfg["coins"][:14]):
        drift = 0.0008 if i % 4 == 0 else 0.0
        r = 0.6 * market + rng.normal(drift, 0.025, len(ts))
        px = 100 * np.exp(np.cumsum(r))
        df = pd.DataFrame({"t": ts, "o": px, "h": px * 1.01, "l": px * 0.99, "c": px, "v": 1e6})
        df.to_csv(DATA_DIR / f"candles_{c}_1d.csv", index=False)
        hrs = [ts[0] + h * 3_600_000 for h in range((days + 1) * 24)]
        base = rng.normal(0.00001, 0.00001, 1)[0]
        rate = base + 0.00001 * np.sin(np.arange(len(hrs)) / 500) + rng.normal(0, 0.000005, len(hrs))
        pd.DataFrame({"time": hrs, "rate": rate}).to_csv(DATA_DIR / f"funding_hl_{c}.csv", index=False)
        meta["hl_ok"].append(c)
        if i < 5:
            h8 = [ts[0] + k * 8 * 3_600_000 for k in range((days + 1) * 3)]
            hl_daily = pd.Series(rate).groupby(np.arange(len(rate)) // 24).sum().values
            by = np.repeat(hl_daily[: len(h8) // 3 + 1], 3)[: len(h8)] / 3 + rng.normal(0, 0.00002, len(h8))
            pd.DataFrame({"time": h8[-360:], "rate": by[-360:]}).to_csv(DATA_DIR / f"funding_bybit_{c}.csv", index=False)
            meta["bybit_ok"].append(c)
    (DATA_DIR / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print("data sintetis ditulis ke", DATA_DIR)


if __name__ == "__main__":
    main()
