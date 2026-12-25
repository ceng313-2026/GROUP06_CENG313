"""Win-rate differences between independent configurations.

Each configuration played its own set of matches against the same opponent,
so the samples are independent (not paired). A draw counts as a match that
was not won. Intervals use Newcombe's hybrid score method (method 10 in
Newcombe, 1998, Statistics in Medicine 17:873-890), built from the Wilson
interval of each proportion.
"""
from __future__ import annotations

import math
from numbers import Integral
from pathlib import Path

import pandas as pd

from .utils import GRAY, PALETTE, wilson_ci

COLUMNS = ["configuration", "matches", "wins", "draws", "losses"]


def _check_counts(wins, n, label: str = "group") -> None:
    for name, value in (("wins", wins), ("matches", n)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{label}: {name} must be an integer, got {value!r}")
    if n <= 0:
        raise ValueError(f"{label}: needs at least one match, got {n}")
    if not 0 <= wins <= n:
        raise ValueError(f"{label}: wins must be between 0 and {n}, got {wins}")


def newcombe_diff_ci(wins_a: int, n_a: int, wins_b: int, n_b: int,
                     z: float = 1.96) -> tuple[float, float, float]:
    """Return (p_a - p_b, lower, upper) for two independent proportions.

    lower = d - sqrt((p_a - l_a)^2 + (u_b - p_b)^2)
    upper = d + sqrt((u_a - p_a)^2 + (p_b - l_b)^2)
    where (l, u) are the Wilson limits from ``utils.wilson_ci``.
    """
    _check_counts(wins_a, n_a, "group A")
    _check_counts(wins_b, n_b, "group B")
    p_a, p_b = wins_a / n_a, wins_b / n_b
    l_a, u_a = wilson_ci(wins_a, n_a, z)
    l_b, u_b = wilson_ci(wins_b, n_b, z)
    d = p_a - p_b
    lower = d - math.sqrt((p_a - l_a) ** 2 + (u_b - p_b) ** 2)
    upper = d + math.sqrt((u_a - p_a) ** 2 + (p_b - l_b) ** 2)
    return d, lower, upper


def validate_match_table(table: pd.DataFrame) -> pd.DataFrame:
    """Check columns and counts; return a copy indexed by configuration."""
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    table = table[COLUMNS].copy()
    if table["configuration"].duplicated().any():
        raise ValueError("configuration names must be unique")
    for col in COLUMNS[1:]:
        if not pd.api.types.is_integer_dtype(table[col]):
            raise ValueError(f"column {col!r} must contain integers")
        if (table[col] < 0).any():
            raise ValueError(f"column {col!r} contains negative counts")
    if (table["matches"] == 0).any():
        raise ValueError("every configuration needs at least one match")
    if (table["wins"] + table["draws"] + table["losses"] != table["matches"]).any():
        raise ValueError("wins + draws + losses must equal matches")
    return table.set_index("configuration")


def load_match_table(path: Path | str) -> pd.DataFrame:
    """Read and validate an aggregated match table (one row per configuration)."""
    return validate_match_table(pd.read_csv(path))


def win_rate_differences(table: pd.DataFrame, reference: str = "Baseline",
                         z: float = 1.96) -> pd.DataFrame:
    """Win rate of every other configuration minus the reference, in percentage points."""
    if "configuration" in table.columns:
        table = validate_match_table(table)
    if reference not in table.index:
        raise ValueError(f"reference configuration {reference!r} not found")
    ref = table.loc[reference]
    rows = []
    for name, row in table.drop(index=reference).iterrows():
        d, lo, hi = newcombe_diff_ci(int(row.wins), int(row.matches),
                                     int(ref.wins), int(ref.matches), z)
        rows.append({
            "configuration": name,
            "wins": int(row.wins),
            "matches": int(row.matches),
            "win_rate": row.wins / row.matches,
            "reference_win_rate": ref.wins / ref.matches,
            "diff_pp": 100 * d,
            "ci_low_pp": 100 * lo,
            "ci_high_pp": 100 * hi,
        })
    return pd.DataFrame(rows).set_index("configuration")


def plot_differences(diffs: pd.DataFrame, ax=None, reference: str = "Baseline"):
    """Horizontal point-and-interval chart with a reference line at zero."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3))
    y = list(range(len(diffs)))
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1, zorder=1)
    ax.hlines(y, diffs["ci_low_pp"], diffs["ci_high_pp"], color=PALETTE[0], linewidth=2, zorder=2)
    ax.scatter(diffs["diff_pp"], y, color=PALETTE[0], zorder=3)
    for i, (d, hi) in enumerate(zip(diffs["diff_pp"], diffs["ci_high_pp"])):
        ax.annotate(f"{d:+.1f} pp", (hi, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9)
    span = max(abs(diffs["ci_low_pp"]).max(), abs(diffs["ci_high_pp"]).max()) + 8
    ax.set(yticks=y, yticklabels=diffs.index, xlim=(-span, span),
           xlabel=f"Win rate minus {reference} (percentage points, Newcombe 95% CI)")
    ax.invert_yaxis()
    return ax
