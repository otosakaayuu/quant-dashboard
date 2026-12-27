"""Data SINTETIS untuk menguji mesin v2 tanpa internet (bukan pasar nyata). Dipakai tes dan tangkapan layar."""
import json
import time

import numpy as np
import pandas as pd

H = 3_600_000
DAY = 86_400_000


def make(data_dir, n_coins=40, days=700, hours=24 * 150, seed=5, mean_revert=True):
    rng = np.random.default_rng(seed)
    data_dir.mkdir(parents=True, exist_ok=True)
    names = ["BTC", "ETH", "SOL"] + [f"C{i:02d}" for i in range(n_coins - 3)]
    end = (int(time.time() * 1000) // DAY) * DAY
    ts = [end - (days - i) * DAY for i in range(days)]
    th = [((end // H) * H) - (hours - i) * H for i in range(hours + 1)]

    def build(T, vol_m, vol_i, ou):
        mk = rng.normal(0, vol_m, T)
        sec = rng.normal(0, vol_m * 0.7, (T, 3))
        out = {}
        for i, n in enumerate(names):
            r = 0.9 * mk + 0.6 * sec[:, i % 3] + rng.normal(0, vol_i, T)
            if ou and mean_revert:
                x = np.zeros(T)
                for t in range(1, T):
                    x[t] = 0.9 * x[t - 1] + rng.normal(0, vol_i)
                r = 0.9 * mk + 0.6 * sec[:, i % 3] + np.diff(x, prepend=0)
            out[n] = r
        return out

    rd = build(days, 0.025, 0.02, False)
    rh = build(hours + 1, 0.004, 0.003, True)
    order = []
    for n in names:
        px = 100 * np.exp(np.cumsum(rd[n]))
        pd.DataFrame({"t": ts, "o": px, "h": px, "l": px, "c": px, "v": 1e6}).to_csv(data_dir / f"candles_{n}_1d.csv", index=False)
        ph = 100 * np.exp(np.cumsum(rh[n]))
        pd.DataFrame({"t": th, "o": ph, "h": ph, "l": ph, "c": ph, "v": 1e4}).to_csv(data_dir / f"candles_{n}_1h.csv", index=False)
        ft = [ts[0] + k * H for k in range(days * 24)]
        base = rng.normal(0.00001, 0.000008)
        rate = base + 0.00001 * np.sin(np.arange(len(ft)) / 300) + rng.normal(0, 0.000004, len(ft))
        pd.DataFrame({"time": ft, "rate": rate}).to_csv(data_dir / f"funding_hl_{n}.csv", index=False)
        order.append(n)
    (data_dir / "universe_candidates.json").write_text(json.dumps(order), encoding="utf-8")
    return names
