"""Paired analysis with explicit sample identity and multiplicity correction."""
from __future__ import annotations
import pandas as pd
from scipy.stats import binomtest, chi2

ALPHA = 0.05


def mcnemar_test(baseline_correct: list[int], repeated_correct: list[int], *, alpha: float = ALPHA) -> dict:
    if not baseline_correct or len(baseline_correct) != len(repeated_correct):
        raise ValueError("nonempty paired sample counts must match")
    if any(x not in (0, 1) for x in baseline_correct + repeated_correct):
        raise ValueError("outcomes must be binary")
    b = sum(a == 1 and z == 0 for a, z in zip(baseline_correct, repeated_correct))
    c = sum(a == 0 and z == 1 for a, z in zip(baseline_correct, repeated_correct))
    discordant = b + c
    statistic = max(0, abs(b - c) - 1) ** 2 / discordant if discordant else 0.0
    method = "exact_binomial" if discordant < 25 else "continuity_corrected_chi2"
    p = (binomtest(b, discordant, p=0.5).pvalue if discordant else 1.0) if discordant < 25 else chi2.sf(statistic, 1)
    return {"p_value": float(p), "chi2_stat": statistic, "b": b, "c": c,
            "n": len(baseline_correct), "method": method, "alpha": alpha,
            "significant": bool(p < alpha)}


def compare_variants(baseline_df: pd.DataFrame, repeated_df: pd.DataFrame) -> dict:
    identity = "example_id" if "example_id" in baseline_df.columns else "idx"
    if identity not in repeated_df.columns:
        raise ValueError("both variants must use the same identity column")
    for frame in (baseline_df, repeated_df):
        if frame.empty or frame[identity].isna().any() or frame[identity].duplicated().any():
            raise ValueError("sample IDs must be nonempty, unique, and not null")
        if "benchmark" in frame and frame["benchmark"].nunique() != 1:
            raise ValueError("compare one benchmark at a time")
    a = baseline_df.sort_values(identity).reset_index(drop=True)
    z = repeated_df.sort_values(identity).reset_index(drop=True)
    if a[identity].tolist() != z[identity].tolist():
        raise ValueError("paired sample IDs differ")
    for column in ("gold", "benchmark", "dataset_revision", "model_revision"):
        if column in a or column in z:
            if column not in a or column not in z or a[column].fillna("").tolist() != z[column].fillna("").tolist():
                raise ValueError(f"paired {column} values differ")
    acc_a, acc_z = a["correct"].mean(), z["correct"].mean()
    result = {"accuracy_baseline": acc_a, "accuracy_repeated": acc_z,
              "delta": acc_z - acc_a, "delta_pct": 100 * (acc_z - acc_a),
              "identity": identity, **mcnemar_test(a["correct"].tolist(), z["correct"].tolist())}
    for column in ("latency_s", "output_tokens", "input_tokens"):
        for name, frame in (("baseline", a), ("repeated", z)):
            if column in frame:
                result[f"{column}_{name}_mean"] = float(frame[column].mean())
    # Keep notebook-compatible latency/output aliases.
    for column, label in (("latency_s", "latency"), ("output_tokens", "output_tokens")):
        for name in ("baseline", "repeated"):
            key = f"{column}_{name}_mean"
            if key in result:
                result[f"{label}_{name}_mean"] = result[key]
    return result


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm family-wise correction; pass the entire predeclared family."""
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be in [0, 1]")
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted, previous = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted


def aggregate_results(all_results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(all_results)
