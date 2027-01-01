import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from v2 import carry, core, factors, statarb, trend  # noqa: E402
from v2 import data as D  # noqa: E402

SP = {"k": 3, "s_bo": 1.25, "s_so": 1.25, "s_bc": 0.75, "s_sc": 0.5}


def ou_returns(T, n, rho, seed, ou=True):
    rng = np.random.default_rng(seed)
    mk = rng.normal(0, 0.01, T)
    cols = {}
    for i in range(n):
        if ou:
            x = np.zeros(T)
            for t in range(1, T):
                x[t] = rho * x[t - 1] + rng.normal(0, 0.01)
            e = np.diff(x, prepend=0)
        else:
            e = rng.normal(0, 0.01, T)
        cols[f"A{i}"] = 0.9 * mk + e
    idx = pd.date_range("2024-01-01", periods=T, freq="D")
    return pd.DataFrame(cols, index=idx)


class CoreTests(unittest.TestCase):
    def test_alpha_beta_recovers(self):
        rng = np.random.default_rng(1)
        m = pd.Series(rng.normal(0, 0.02, 800), index=pd.date_range("2022-01-01", periods=800))
        r = 0.0005 + 0.5 * m + rng.normal(0, 0.005, 800)
        ab = core.alpha_beta(r, m)
        self.assertAlmostEqual(ab["beta"], 0.5, delta=0.05)
        self.assertGreater(ab["alpha_t"], 2)

    def test_dsr_penalizes_trials(self):
        rng = np.random.default_rng(2)
        r = pd.Series(rng.normal(0.0006, 0.01, 700))
        self.assertGreater(core.dsr(r, 1), core.dsr(r, 50))

    def test_noise_sharpe_ci_covers_zero(self):
        rng = np.random.default_rng(3)
        r = pd.Series(rng.normal(0, 0.01, 800))
        lo, hi = core.boot_ci(r)
        self.assertLess(lo, 0.0 + 0.5)
        self.assertGreater(hi, -0.5)

    def test_days_needed(self):
        self.assertIsNone(core.days_needed(-1, 2.5))
        self.assertLess(core.days_needed(4, 2.5), core.days_needed(2, 2.5))


class TrendTests(unittest.TestCase):
    def test_trending_assets_profit_and_vol_targeted(self):
        rng = np.random.default_rng(4)
        T = 900
        idx = pd.date_range("2022-01-01", periods=T)
        cols = {}
        for i in range(12):
            drift = np.sign(rng.normal()) * 0.0015
            reg = np.cumsum(rng.normal(0, 1, T // 60 + 1)) * 0.0015
            d = np.repeat(reg, 60)[:T]
            cols[f"X{i}"] = 100 * np.exp(np.cumsum(drift + d + rng.normal(0, 0.02, T)))
        close = pd.DataFrame(cols, index=idx)
        fund = pd.DataFrame(0.0, index=idx, columns=close.columns)
        p = {"lookbacks": [20, 40, 80, 160], "vol_win": 30, "port_vol_win": 60}
        res = trend.run(close, fund, p, 0.10, 7.5, False)
        vol = res["net"].std() * np.sqrt(365)
        self.assertTrue(0.03 < vol < 0.25, vol)
        self.assertGreater(core.sharpe(res["gross"]), 0.3)


class StatArbTests(unittest.TestCase):
    def test_profitable_when_residuals_mean_revert(self):
        R = ou_returns(900, 30, 0.85, 7, True)
        res = statarb.run(R, None, SP, 60, 5, 0.10, 0.0, 365, 60)
        self.assertGreater(core.sharpe(res["gross"]), 1.0)

    def test_no_edge_on_noise(self):
        sh = []
        for seed in (20, 21, 22, 23, 24, 25):
            R = ou_returns(900, 30, 0.0, seed, False)
            sh.append(core.sharpe(statarb.run(R, None, SP, 60, 5, 0.10, 0.0, 365, 60)["gross"]))
        self.assertLess(abs(float(np.mean(sh))), 0.9)   # rata-rata di data acak mendekati 0

    def test_costs_reduce_return(self):
        R = ou_returns(600, 20, 0.85, 9, True)
        a = statarb.run(R, None, SP, 60, 5, 0.10, 0.0, 365, 60)
        b = statarb.run(R, None, SP, 60, 5, 0.10, 20.0, 365, 60)
        self.assertGreater(a["net"].sum(), b["net"].sum())

    def test_no_lookahead_future_shock(self):
        R = ou_returns(500, 20, 0.85, 10, True)
        a = statarb.run(R, None, SP, 60, 5, 0.10, 5.0, 365, 60)["net"]
        R2 = R.copy()
        R2.iloc[400:] = R2.iloc[400:] * 3
        b = statarb.run(R2, None, SP, 60, 5, 0.10, 5.0, 365, 60)["net"]
        i = a.index[a.index < R.index[399]]
        pd.testing.assert_series_equal(a.loc[i], b.loc[i], check_exact=False, atol=1e-9)


class FactorCarryTests(unittest.TestCase):
    def test_factor_runs_and_ic_positive_for_planted_signal(self):
        rng = np.random.default_rng(11)
        T, n = 500, 24
        idx = pd.date_range("2023-01-01", periods=T)
        quality = rng.normal(0, 1, n)
        r = rng.normal(0, 0.02, (T, n)) - 0.0008 * quality[None, :]   # vol rendah / funding rendah tidak dipakai; momentum acak
        close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=[f"Z{i}" for i in range(n)])
        fund = pd.DataFrame(0.0001 * quality[None, :].repeat(T, 0) + rng.normal(0, 0.00003, (T, n)), index=idx, columns=close.columns)
        p = {"rebalance_days": 7, "mom_days": 60, "rev_days": 5, "vol_days": 30, "carry_days": 30}
        out, ics = factors.run(close, fund, p, 0.10, 7.5)
        self.assertIn("composite", out)
        self.assertGreater(ics["carry"]["ic"], 0)     # funding rendah -> return tinggi pada data tanam

    def test_carry_picks_highest_funding(self):
        idx = pd.date_range("2024-01-01", periods=120)
        fund = pd.DataFrame({"A": 0.0004, "B": 0.0001, "C": -0.0002, "D": 0.0003}, index=idx)
        p = {"lookback": 7, "top_k": 2, "min_apr": 0.10}
        res = carry.run(fund, p, 17.5, ["A", "B", "C", "D"])
        last = res["W"].iloc[-1]
        self.assertGreater(last["A"], 0)
        self.assertGreater(last["D"], 0)
        self.assertEqual(last["C"], 0)
        self.assertGreater(res["net"].iloc[-1], 0)


    def test_lowvol_portfolio_earns_when_planted(self):
        import numpy as np, pandas as pd
        from v2 import factors, core
        rng = np.random.default_rng(3)
        T, n = 1500, 40
        idx = pd.date_range("2020-01-01", periods=T)
        vol = rng.uniform(0.01, 0.06, n)
        mu = 0.0015 * (0.06 - vol) / 0.05
        r = rng.normal(0, 1, (T, n)) * vol + mu
        cols = [f"Q{i}" for i in range(n)]
        close = pd.DataFrame(100 * np.cumprod(1 + r, 0), index=idx, columns=cols)
        fund = pd.DataFrame(rng.normal(0.0001, 0.0001, (T, n)), index=idx, columns=cols)
        p = {"rebalance_days": 7, "mom_days": 60, "rev_days": 5, "vol_days": 30, "carry_days": 30}
        out, ics = factors.run(close, fund, p, 0.10, 0.0)
        self.assertGreater(ics["lowvol"]["t"], 2.5)
        self.assertGreater(core.sharpe(out["lowvol"]["net"]), 0.5)


    def test_short_conditional_only_short_and_no_lookahead(self):
        import numpy as np, pandas as pd
        from v2 import trend
        tp = {"lookbacks": [20, 40, 80, 160], "vol_win": 30, "port_vol_win": 60, "max_gross": 2.0}
        rng = np.random.default_rng(1)
        T, n = 700, 15
        idx = pd.date_range("2021-01-01", periods=T)
        m = np.r_[rng.normal(0.002, 0.02, 400), rng.normal(-0.003, 0.03, 300)]
        close = pd.DataFrame(100 * np.cumprod(1 + m[:, None] + rng.normal(0, 0.03, (T, n)), 0), index=idx)
        btc = close.mean(axis=1)
        fund = pd.DataFrame(0.0, index=idx, columns=close.columns)
        a = trend.run(close, fund, tp, 0.10, 7.5, "short_cond", btc=btc)
        b = trend.run(close.iloc[:500], fund.iloc[:500], tp, 0.10, 7.5, "short_cond", btc=btc.iloc[:500])
        self.assertLessEqual(float(a["W"].max().max()), 1e-12)
        self.assertLess(float((a["W"].iloc[:500] - b["W"]).abs().max().max()), 1e-9)


class EndToEnd(unittest.TestCase):
    def test_run_full_with_synthetic(self):
        import demo_v2
        import v2.run as vr
        cfg = {"coins": ["BTC", "ETH", "SOL"], "v2": {
            "enabled": True, "n_universe": 30, "min_history_days": 200, "extra_trials": 3, "min_days_gate": 90, "target_vol": 0.10,
            "cost_bps_crypto": 7.5, "cost_bps_tradfi": 13.0,
            "trend": {"lookbacks": [20, 40, 80, 160], "vol_win": 30, "port_vol_win": 60, "max_gross": 2.0},
            "statarb": {**SP, "hourly": {"win": 720, "refit": 24}, "daily": {"win": 60, "refit": 5}},
            "factor": {"rebalance_days": 7, "mom_days": 60, "rev_days": 5, "vol_days": 30, "carry_days": 30},
            "carry": {"top_k": 5, "lookback": 7, "min_apr": 0.10, "universe_top": 20, "cost_bps": 17.5}}}
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            demo_v2.make(dd, n_coins=36, days=500, hours=24 * 100)
            out = vr.run(cfg, dd, None, "2026-12-01")
            self.assertEqual(out["status"], "ok")
            ids = {i["id"] for i in out["items"]}
            for need in ("T_LS", "T_LO", "T_SC", "SA_H", "SA_D", "F_COMP", "C_FUND", "PORT"):
                self.assertIn(need, ids)
            out2 = vr.run(cfg, dd, None, "2026-12-15")
            self.assertEqual(out2["lock"], "2026-12-01")           # universe dan kunci stabil
            it = [i for i in out2["items"] if i["id"] == "T_LS"][0]
            self.assertEqual(it["locked"], "2026-12-01")


    def test_lock_stable_when_coin_drops_from_candidates_and_rebases_old_reset(self):
        import json, os, shutil, tempfile
        from pathlib import Path
        from v2 import run
        cfg = json.load(open(Path(__file__).resolve().parent.parent / "config.json"))
        demo = Path("/tmp/demo2/data")
        if not demo.exists():
            self.skipTest("data demo tidak ada")
        d = Path(tempfile.mkdtemp())
        shutil.copytree(demo, d, dirs_exist_ok=True)
        os.environ["HYP_TODAY"] = "2026-12-27"
        run.run(cfg, d)
        st = json.load(open(d / "v2_state.json"))
        before = {k: (v["hash"], v["locked"]) for k, v in st.items() if k.startswith("v2:")}
        cand = json.load(open(d / "universe_candidates.json"))
        victim = [c for c in st["_universe"]["coins"] if c not in cfg["coins"]][0]
        cand.remove(victim)
        json.dump(cand, open(d / "universe_candidates.json", "w"))
        os.environ["HYP_TODAY"] = "2026-12-30"
        run.run(cfg, d)
        st = json.load(open(d / "v2_state.json"))
        for k, v in before.items():
            self.assertEqual((st[k]["hash"], st[k]["locked"]), v, k)
        # migrasi: keadaan lama = riwayat 2 entri karena reset palsu
        for k in list(st):
            if k.startswith("v2:") and k != "v2:PORT":
                st[k]["hash"] = "lama"
                st[k]["history"] = [{"hash": "x", "locked": "2026-12-27"}, {"hash": "lama", "locked": "2026-12-30"}]
                st[k]["locked"] = "2026-12-30"
        st.pop("_mig1", None)
        json.dump(st, open(d / "v2_state.json", "w"))
        os.environ["HYP_TODAY"] = "2026-12-31"
        run.run(cfg, d)
        st = json.load(open(d / "v2_state.json"))
        self.assertEqual(st["v2:T_LO"]["locked"], "2026-12-27")
        self.assertEqual(len(st["v2:T_LO"]["history"]), 1)
        os.environ["HYP_TODAY"] = "2027-01-01"
        run.run(cfg, d)
        st = json.load(open(d / "v2_state.json"))
        self.assertEqual(st["v2:T_LO"]["locked"], "2026-12-27")


if __name__ == "__main__":
    unittest.main()
