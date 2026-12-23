"""Uji dasar dengan data sintetis. Jalankan: python -m unittest discover -s tests"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import analyze as A  # noqa: E402


def panel(seed, n=700, coins=8, drift=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    r = rng.normal(drift, 0.03, (n, coins))
    close = pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), index=idx, columns=[f"C{i}" for i in range(coins)])
    return close, pd.DataFrame(0.0, index=idx, columns=close.columns)


class Tests(unittest.TestCase):
    def test_required_half_life_matches_doc(self):
        self.assertAlmostEqual(A.required_half_life(10), 5.06, places=1)
        self.assertAlmostEqual(A.required_half_life(30), 1.69, places=1)
        self.assertAlmostEqual(A.required_half_life(60), 0.84, places=1)

    def test_half_life_ar1(self):
        rng = np.random.default_rng(1)
        x = [0.0]
        for _ in range(3000):
            x.append(0.8 * x[-1] + rng.normal())
        self.assertAlmostEqual(A.half_life(x), math.log(0.5) / math.log(0.8), delta=0.6)
        hl = A.half_life(np.cumsum(rng.normal(size=500)) + 100)  # jalan acak: sangat persisten
        self.assertTrue(hl is None or hl > 30)

    def test_no_lookahead(self):
        close, fund = panel(3)
        d1, _, w1 = A.trend_backtest(close, fund, 40, 0.1, False, 7.5)
        c2 = close.copy()
        c2.iloc[-1] = c2.iloc[-1] * 5  # ubah harga terakhir saja
        d2, _, w2 = A.trend_backtest(c2, fund, 40, 0.1, False, 7.5)
        pd.testing.assert_frame_equal(w1.iloc[:-1], w2.iloc[:-1])  # bobot masa lalu tidak berubah
        pd.testing.assert_series_equal(d1.iloc[:-1], d2.iloc[:-1])  # return masa lalu tidak berubah

    def test_costs_reduce_returns(self):
        close, fund = panel(4)
        free, _, _ = A.trend_backtest(close, fund, 20, 0.2, False, 0.0)
        paid, _, _ = A.trend_backtest(close, fund, 20, 0.2, False, 50.0)
        self.assertLess(paid.sum(), free.sum())

    def test_funding_cost_applied(self):
        close, fund = panel(5, drift=0.002)
        f_pos = pd.DataFrame(0.001, index=close.index, columns=close.columns)  # long membayar funding
        a, _, _ = A.trend_backtest(close, fund, 20, 0.2, True, 0.0)
        b, _, _ = A.trend_backtest(close, f_pos, 20, 0.2, True, 0.0)
        self.assertLess(b.sum(), a.sum())

    def test_noise_fails_dsr_and_trend_passes_raw(self):
        cfg = {"fee_taker_bps": 4.5, "slippage_bps": 3, "lock_date": None, "extra_trials": 0,
               "trend_grid": {"lookbacks": [20, 40, 80, 120], "vols": [0.1, 0.2], "modes": ["long_only", "long_short"]}}
        close, fund = panel(11, n=900, coins=10)  # derau murni
        res, _ = A.run_trend(cfg, close, fund)
        dsr_gate = [g for g in res["gates"] if g["id"] == "DSR"][0]
        self.assertNotEqual(dsr_gate["status"], "lulus", "derau tidak boleh tampak jago")
        # tren sintetis kuat: aset naik-turun berkepanjangan
        rng = np.random.default_rng(2)
        idx = pd.date_range("2022-01-01", periods=1100, freq="D")
        cols = {}
        for i in range(10):
            regime = np.repeat(rng.choice([-1, 1], 11), 100)
            cols[f"T{i}"] = 100 * np.exp(np.cumsum(regime * 0.004 + rng.normal(0, 0.01, 1100)))
        tclose = pd.DataFrame(cols, index=idx)
        tres, _ = A.run_trend(cfg, tclose, pd.DataFrame(0.0, index=idx, columns=tclose.columns))
        self.assertGreater(tres["best"]["sharpe_sel"], 1.0)

    def test_bh(self):
        self.assertEqual(A.bh_pass([0.001, 0.2, 0.9], 0.10), [True, False, False])

    def test_lock_date_splits_forward(self):
        cfg = {"fee_taker_bps": 4.5, "slippage_bps": 3, "lock_date": "2025-01-01", "extra_trials": 0,
               "trend_grid": {"lookbacks": [20, 40], "vols": [0.1], "modes": ["long_only", "long_short"]}}
        close, fund = panel(8, n=1100, coins=8)
        res, _ = A.run_trend(cfg, close, fund)
        self.assertEqual(res["status"], "ok")
        self.assertGreater(res["n_fwd"], 90)
        self.assertTrue(all(g["status"] != "menunggu" for g in res["gates"] if g["id"] in ("FWD", "DDF")))


if __name__ == "__main__":
    unittest.main()
