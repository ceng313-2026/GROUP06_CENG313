"""Run from the project root: python -m unittest discover -s tests -p "test_comparison.py" -v"""
import math
import unittest
from pathlib import Path

import pandas as pd

from src import comparison, utils

CSV = Path(__file__).resolve().parents[1] / "analyses" / "test_matches.csv"


def table(rows):
    return pd.DataFrame(rows, columns=comparison.COLUMNS)


class NewcombeTests(unittest.TestCase):
    def test_published_example(self):
        # Newcombe (1998), example (a): 56/70 vs 48/80, method 10 gives 0.0524 to 0.3339.
        d, lo, hi = comparison.newcombe_diff_ci(56, 70, 48, 80)
        self.assertAlmostEqual(d, 0.2)
        self.assertAlmostEqual(lo, 0.0524, places=4)
        self.assertAlmostEqual(hi, 0.3339, places=4)

    def test_built_from_wilson_limits(self):
        l1, u1 = utils.wilson_ci(55, 100)
        l2, u2 = utils.wilson_ci(48, 100)
        d, lo, hi = comparison.newcombe_diff_ci(55, 100, 48, 100)
        self.assertAlmostEqual(lo, d - math.hypot(0.55 - l1, u2 - 0.48))
        self.assertAlmostEqual(hi, d + math.hypot(u1 - 0.55, 0.48 - l2))

    def test_equal_rates_give_zero_and_symmetric_interval(self):
        d, lo, hi = comparison.newcombe_diff_ci(48, 100, 48, 100)
        self.assertEqual(d, 0.0)
        self.assertAlmostEqual(lo, -hi)
        self.assertLess(lo, 0)
        # Same rate with different sample sizes is still a zero difference.
        d, lo, hi = comparison.newcombe_diff_ci(24, 50, 48, 100)
        self.assertAlmostEqual(d, 0.0)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_reversing_groups_flips_sign_and_swaps_limits(self):
        for a, n, b, m in [(55, 100, 48, 100), (47, 100, 48, 100), (3, 20, 40, 60), (0, 10, 10, 10)]:
            d, lo, hi = comparison.newcombe_diff_ci(a, n, b, m)
            rd, rlo, rhi = comparison.newcombe_diff_ci(b, m, a, n)
            self.assertAlmostEqual(rd, -d)
            self.assertAlmostEqual(rlo, -hi)
            self.assertAlmostEqual(rhi, -lo)
            self.assertTrue(-1 <= lo <= d <= hi <= 1)

    def test_zero_matches_rejected(self):
        with self.assertRaises(ValueError):
            comparison.newcombe_diff_ci(0, 0, 48, 100)
        with self.assertRaises(ValueError):
            comparison.newcombe_diff_ci(48, 100, 0, 0)

    def test_invalid_counts_rejected(self):
        for args in [(-1, 100, 48, 100), (101, 100, 48, 100), (48, -5, 48, 100),
                     (48.5, 100, 48, 100), (True, 1, 48, 100), (48, 100, 48, 100.0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                comparison.newcombe_diff_ci(*args)


class TableTests(unittest.TestCase):
    def test_draws_count_as_not_won(self):
        t = table([["Baseline", 10, 5, 0, 5], ["A", 10, 5, 2, 3]])
        row = comparison.win_rate_differences(t).loc["A"]
        self.assertAlmostEqual(row.win_rate, 0.5)
        self.assertAlmostEqual(row.diff_pp, 0.0)

    def test_invalid_tables_rejected(self):
        bad = {
            "zero matches": table([["Baseline", 0, 0, 0, 0], ["A", 10, 5, 0, 5]]),
            "sum mismatch": table([["Baseline", 10, 5, 0, 4], ["A", 10, 5, 0, 5]]),
            "negative": table([["Baseline", 10, 12, 0, -2], ["A", 10, 5, 0, 5]]),
            "duplicate": table([["Baseline", 10, 5, 0, 5], ["Baseline", 10, 5, 0, 5]]),
            "non-integer": table([["Baseline", 10, 5.5, 0, 4.5], ["A", 10, 5, 0, 5]]),
        }
        for name, t in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                comparison.win_rate_differences(t)
        with self.assertRaises(ValueError):
            comparison.win_rate_differences(table([["A", 10, 5, 0, 5]]))  # no reference

    def test_test_matches_csv(self):
        diffs = comparison.win_rate_differences(comparison.load_match_table(CSV))
        self.assertEqual(list(diffs.index), ["Tactical only", "Deck only", "Search", "Tactical + deck"])
        self.assertAlmostEqual(diffs.loc["Tactical only", "diff_pp"], 0.0)
        self.assertAlmostEqual(diffs.loc["Search", "diff_pp"], 7.0)
        self.assertAlmostEqual(diffs.loc["Deck only", "diff_pp"], -1.0)
        self.assertTrue((diffs.ci_low_pp < 0).all() and (diffs.ci_high_pp > 0).all())


if __name__ == "__main__":
    unittest.main()
