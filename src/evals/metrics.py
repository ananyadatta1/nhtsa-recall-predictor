"""
Metrics for ranking vehicles by recall risk.

Accuracy is useless here: always answering "no recall" is right about 88% of
the time. These metrics ask whether the top of the list is worth reviewing.
"""

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, brier_score_loss

TOP_K = 50


def flag_top_k(table: pl.DataFrame, scores: np.ndarray, k: int = TOP_K) -> pl.DataFrame:
    """The k highest-scoring vehicles in each quarter. Ties break by name, never by label."""
    return (
        table.with_columns(pl.Series("score", scores))
        .sort(["snapshot", "score", "make", "model", "year"], descending=[False, True, False, False, False])
        .group_by("snapshot", maintain_order=True)
        .head(k)
    )


def ranking_metrics(table: pl.DataFrame, scores: np.ndarray, k: int = TOP_K) -> dict[str, float]:
    flagged = flag_top_k(table, scores, k)
    hits = flagged.filter(pl.col("label") == 1)
    lead_days = (hits["next_recall"] - hits["snapshot"]).dt.total_days()
    return {
        "pr_auc": float(average_precision_score(table["label"].to_numpy(), scores)),
        f"precision_at_{k}": float(flagged["label"].mean()),
        f"recall_at_{k}": hits.height / max(int(table["label"].sum()), 1),
        # Days between the quarter end and the recall report, for correct flags only.
        "median_lead_days": float(lead_days.median()) if hits.height else float("nan"),
    }


def calibration_table(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> pl.DataFrame:
    """Equal-sized bins, lowest risk first. Calibrated means predicted is close to actual."""
    order = np.argsort(probs, kind="stable")
    return pl.DataFrame(
        [
            {"bin": i + 1, "rows": len(ix), "predicted": float(probs[ix].mean()), "actual": float(labels[ix].mean())}
            for i, ix in enumerate(np.array_split(order, bins))
            if len(ix)
        ]
    )


def calibration_metrics(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> dict[str, float]:
    table = calibration_table(labels, probs, bins)
    gap = (table["predicted"] - table["actual"]).abs()
    return {
        "brier": float(brier_score_loss(labels, probs)),
        # Average gap between predicted and actual recall rate.
        "calibration_error": float((gap * table["rows"]).sum() / table["rows"].sum()),
    }


def bootstrap_pr_auc(
    table: pl.DataFrame, scores: dict[str, np.ndarray], rounds: int = 500, seed: int = 0
) -> dict[str, np.ndarray]:
    """
    PR-AUC on resampled data, for every model on the same resamples.

    Whole make and model families are resampled together. A 2019 and a 2020
    F-150 often share one recall, so treating rows as independent would make
    the results look more certain than they are.
    """
    labels = table["label"].to_numpy()
    family = table.select(pl.struct("make", "model").rank("dense")).to_series().to_numpy() - 1
    n_families = int(family.max()) + 1
    rng = np.random.default_rng(seed)
    out = {name: np.empty(rounds) for name in scores}
    for i in range(rounds):
        weights = np.bincount(rng.integers(0, n_families, n_families), minlength=n_families)[family]
        for name, s in scores.items():
            out[name][i] = average_precision_score(labels, s, sample_weight=weights)
    return out
