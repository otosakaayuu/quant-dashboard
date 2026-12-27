"""Pemuat data v2 dari CSV di data/ (harian dan per jam)."""
import datetime as dt
import json

import numpy as np
import pandas as pd


def load_daily(coins, data_dir, min_days):
    today = int(dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
    closes, funds, skipped = {}, {}, {}
    for c in coins:
        p = data_dir / f"candles_{c}_1d.csv"
        if not p.exists():
            skipped[c] = "tidak ada data"
            continue
        df = pd.read_csv(p)
        df = df[df["t"] < today]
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
            day[g.count() < 20] = np.nan
            funds[c] = day
    if not closes:
        return pd.DataFrame(), pd.DataFrame(), skipped
    close = pd.DataFrame(closes).sort_index()
    fund = pd.DataFrame(funds).reindex(close.index).reindex(columns=close.columns) if funds else pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    return close, fund, skipped


def load_hourly(coins, data_dir):
    now_h = pd.Timestamp.now(tz="UTC").floor("h").tz_localize(None)
    closes, funds = {}, {}
    for c in coins:
        p = data_dir / f"candles_{c}_1h.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        idx = pd.DatetimeIndex(pd.to_datetime(df["t"], unit="ms")).floor("h")
        s = pd.Series(df["c"].values, index=idx)
        s = s[~s.index.duplicated(keep="last")]
        closes[c] = s[s.index < now_h]
        fp = data_dir / f"funding_hl_{c}.csv"
        if fp.exists():
            f = pd.read_csv(fp)
            fi = pd.DatetimeIndex(pd.to_datetime(f["time"], unit="ms")).floor("h")
            fs = pd.Series(f["rate"].values, index=fi)
            funds[c] = fs[~fs.index.duplicated(keep="last")]
    if not closes:
        return pd.DataFrame(), pd.DataFrame()
    close = pd.DataFrame(closes).sort_index()
    full = pd.date_range(close.index[0], close.index[-1], freq="h")
    close = close.reindex(full)
    fund = pd.DataFrame(funds).reindex(full).reindex(columns=close.columns) if funds else pd.DataFrame(np.nan, index=full, columns=close.columns)
    return close, fund


def load_candidates(data_dir, fallback):
    p = data_dir / "universe_candidates.json"
    if p.exists():
        try:
            lst = json.loads(p.read_text(encoding="utf-8"))
            if lst:
                return [str(x) for x in lst]
        except Exception:  # noqa: BLE001
            pass
    return list(fallback)


def collection_status(data_dir, coins):
    """Seberapa banyak data yang sudah menumpuk (untuk ditampilkan)."""
    out = {}
    hrs = []
    for c in coins:
        p = data_dir / f"candles_{c}_1h.csv"
        if p.exists():
            try:
                hrs.append(len(pd.read_csv(p, usecols=["t"])))
            except Exception:  # noqa: BLE001
                pass
    out["hourly_median_bars"] = int(np.median(hrs)) if hrs else 0
    out["hourly_coins"] = len(hrs)
    for name, key in (("snap_ctx.csv", "ctx"), ("snap_spot.csv", "spot")):
        p = data_dir / name
        if p.exists():
            try:
                df = pd.read_csv(p, usecols=["time"])
                out[key + "_rows"] = int(len(df))
                out[key + "_days"] = int(pd.to_datetime(df["time"]).dt.normalize().nunique())
            except Exception:  # noqa: BLE001
                out[key + "_rows"] = 0
                out[key + "_days"] = 0
        else:
            out[key + "_rows"] = 0
            out[key + "_days"] = 0
    return out
