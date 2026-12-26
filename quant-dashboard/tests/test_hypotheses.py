import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hypotheses as H  # noqa: E402
from analyze import half_life  # noqa: E402

P = {"n_pairs": 3, "form_days": 180, "z_win": 60, "z_in": 2.0, "z_out": 0.5, "z_stop": 4.0, "hl_min": 2, "hl_max": 30, "cost_bps": 0.0}


def synth(n=500, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    x = np.cumsum(rng.normal(0, 0.02, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.85 * ou[i - 1] + rng.normal(0, 0.02)
    y = 0.8 * x + ou
    z = np.cumsum(rng.normal(0, 0.02, n))
    return pd.DataFrame({"A": np.exp(y + 4), "B": np.exp(x + 4), "C": np.exp(z + 4)}, index=idx)


class TestHyp(unittest.TestCase):
    def test_lock_stable_and_revisions(self):
        st = {}
        e, new = H.lock_entry(st, "P1", {"a": 1}, "u", "2026-01-01")
        self.assertTrue(new)
        e2, new2 = H.lock_entry(st, "P1", {"a": 1}, "u", "2026-02-01")
        self.assertFalse(new2)
        self.assertEqual(e2["locked"], "2026-01-01")
        _, new3 = H.lock_entry(st, "P1", {"a": 2}, "u", "2026-03-01")
        self.assertTrue(new3)
        self.assertEqual(H.k_total(st), 2)
        self.assertEqual(st["P1"]["locked"], "2026-03-01")

    def test_z_grows_with_k(self):
        self.assertLess(H.z_for_k(1), H.z_for_k(5))
        self.assertLess(H.z_for_k(5), H.z_for_k(50))

    def test_pairs_found_and_profitable_without_cost(self):
        c = synth()
        pairs = H.choose_pairs(c, "2026-03-01", P, half_life)
        self.assertTrue(any({p["a"], p["b"]} == {"A", "B"} for p in pairs))
        pr = next(p for p in pairs if {p["a"], p["b"]} == {"A", "B"})
        pnl = H.pair_pnl(c, pr, P)
        self.assertGreater(pnl.mean(), 0)
        heavy = dict(P, cost_bps=200.0)
        self.assertLess(H.pair_pnl(c, pr, heavy).sum(), pnl.sum())

    def test_choice_ignores_data_after_lock(self):
        c = synth()
        lock = "2026-03-01"
        a = H.choose_pairs(c, lock, P, half_life)
        c2 = c.copy()
        c2.loc[c2.index >= lock, "A"] *= np.exp(np.linspace(0, 3, int((c2.index >= lock).sum())))
        b = H.choose_pairs(c2, lock, P, half_life)
        self.assertEqual(a, b)

    def test_summary_only_counts_forward(self):
        idx = pd.date_range("2026-01-01", periods=200, freq="D")
        r = pd.Series(0.0, index=idx)
        r.iloc[:100] = 0.05
        r.iloc[100:] = np.random.default_rng(0).normal(0, 0.001, 100)
        s = H.summarize(r, str(idx[100].date()), 2.0, 90, 365)
        self.assertEqual(s["n_fwd"], 100)
        self.assertLess(abs(s["ret_fwd"]), 0.05)


if __name__ == "__main__":
    unittest.main()
