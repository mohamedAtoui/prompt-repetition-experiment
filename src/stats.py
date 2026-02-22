"""Statistical analysis — McNemar's test, latency comparison, results aggregation."""

from __future__ import annotations

import pandas as pd
from scipy.stats import chi2


def mcnemar_test(
    baseline_correct: list[int],
    repeated_correct: list[int],
) -> dict:
    """Run McNemar's test on paired binary outcomes.

    Parameters
    ----------
    baseline_correct : list[int]
        Per-sample 0/1 outcomes for the baseline variant.
    repeated_correct : list[int]
        Per-sample 0/1 outcomes for the repeated variant.

    Returns
    -------
    dict with keys: p_value, chi2_stat, b (baseline-only correct),
    c (repeated-only correct), significant (at p < 0.1).
    """
    assert len(baseline_correct) == len(repeated_correct), (
        "Sample counts must match"
    )

    b = sum(
        1 for bl, rp in zip(baseline_correct, repeated_correct)
        if bl == 1 and rp == 0
    )
    c = sum(
        1 for bl, rp in zip(baseline_correct, repeated_correct)
        if bl == 0 and rp == 1
    )

    if b + c == 0:
        return {
            "p_value": 1.0,
            "chi2_stat": 0.0,
            "b": b,
            "c": c,
            "significant": False,
        }

    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - chi2.cdf(chi2_stat, df=1)

    return {
        "p_value": p_value,
        "chi2_stat": chi2_stat,
        "b": b,
        "c": c,
        "significant": p_value < 0.1,
    }


def compare_variants(
    baseline_df: pd.DataFrame,
    repeated_df: pd.DataFrame,
) -> dict:
    """Compare baseline and repeated evaluation DataFrames.

    Both DataFrames should come from ``eval_utils.evaluate()`` or
    ``nameindex.evaluate()`` and must have the same samples in the same
    order (matched by ``idx``).

    Returns
    -------
    dict with accuracy_baseline, accuracy_repeated, delta,
    mcnemar results, and latency stats.
    """
    baseline_df = baseline_df.sort_values("idx").reset_index(drop=True)
    repeated_df = repeated_df.sort_values("idx").reset_index(drop=True)

    acc_base = baseline_df["correct"].mean()
    acc_rep = repeated_df["correct"].mean()

    mcnemar = mcnemar_test(
        baseline_df["correct"].tolist(),
        repeated_df["correct"].tolist(),
    )

    return {
        "accuracy_baseline": acc_base,
        "accuracy_repeated": acc_rep,
        "delta": acc_rep - acc_base,
        "delta_pct": (acc_rep - acc_base) * 100,
        **mcnemar,
        "latency_baseline_mean": baseline_df["latency_s"].mean(),
        "latency_repeated_mean": repeated_df["latency_s"].mean(),
        "output_tokens_baseline_mean": baseline_df["output_tokens"].mean(),
        "output_tokens_repeated_mean": repeated_df["output_tokens"].mean(),
    }


def aggregate_results(all_results: list[dict]) -> pd.DataFrame:
    """Combine a list of per-run result dicts into a summary DataFrame.

    Each dict in *all_results* should have at least:
        model, benchmark, variant, accuracy
    Additional keys (p_value, delta, latency, etc.) are preserved.
    """
    return pd.DataFrame(all_results)
