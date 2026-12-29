"""
Train the baselines and log every run to a local MLflow database.

Usage:
    python -m src.models.train_models
    mlflow ui --backend-store-uri sqlite:///mlflow.db

This script never reads the test set. That is scored once, for the final model.
"""

import hashlib
import os
import subprocess
import tempfile
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import polars as pl
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.evals.metrics import TOP_K, bootstrap_pr_auc, calibration_metrics, calibration_table, ranking_metrics
from src.features.build_snapshots import HORIZON_DAYS

DATA = Path("data/processed")
SEED = 42
# Listed here because letting MLflow work these out is slow for every model.
REQUIREMENTS = [f"{name}=={version(name)}" for name in ("scikit-learn", "xgboost", "pandas", "numpy")]
# MLflow refuses to load unfamiliar types unless they are named. These are our own model's.
TRUSTED_TYPES = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]

HISTORY = ["vehicle_age", "past_recalls", "days_since_recall", "never_recalled"]
COMPLAINTS = [
    "complaints_12m", "complaints_3m", "growth", "crash_rate", "fire_rate",
    "injury_rate", "death_rate", "top_component_share",
]
CATEGORY = ["top_component"]
FEATURE_SETS = {"history": HISTORY, "history_and_complaints": HISTORY + COMPLAINTS + CATEGORY}
XGB_GRID = [{"max_depth": d, "n_estimators": n} for d in (3, 4, 6) for n in (100, 200, 400)]


def model_inputs(table: pl.DataFrame, features: list[str]) -> pd.DataFrame:
    """Model-ready columns. Only fixed formulas here, so nothing is learned from the data."""
    return (
        table.with_columns(
            pl.col("days_since_recall").is_null().cast(pl.Float64).alias("never_recalled"),
            pl.col("days_since_recall").fill_null(0),
            # Counts run from 3 to thousands, so use a log scale.
            pl.col("complaints_12m", "complaints_3m", "past_recalls").cast(pl.Float64).log1p(),
        )
        .select(pl.col([f for f in features if f not in CATEGORY]).cast(pl.Float64), *[f for f in features if f in CATEGORY])
        .to_pandas()
    )


def make_model(kind: str, features: list[str], **params) -> Pipeline:
    numeric = [f for f in features if f not in CATEGORY]
    steps = [("numeric", StandardScaler(), numeric)]
    if set(features) & set(CATEGORY):
        steps.append(("component", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), CATEGORY))
    if kind == "logistic":
        model = LogisticRegression(max_iter=2000, **params)
    else:
        model = XGBClassifier(
            learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=4, **params
        )
    return Pipeline([("prepare", ColumnTransformer(steps)), ("model", model)])


def tuning_folds(train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Earlier and later parts of the training set, with the same label gap as the main split."""
    dates = train["snapshot"].unique().sort()
    fit_end = dates[len(dates) // 2 - 1]
    check_start = fit_end + timedelta(days=HORIZON_DAYS)
    return train.filter(pl.col("snapshot") <= fit_end), train.filter(pl.col("snapshot") > check_start)


def tune_xgboost(train: pl.DataFrame, features: list[str]) -> tuple[dict, float]:
    """Pick settings inside the training set, so validation stays a fair comparison."""
    fit, check = tuning_folds(train)
    x_fit, x_check = model_inputs(fit, features), model_inputs(check, features)
    results = []
    for params in XGB_GRID:
        model = make_model("xgboost", features, **params).fit(x_fit, fit["label"].to_numpy())
        results.append(average_precision_score(check["label"].to_numpy(), model.predict_proba(x_check)[:, 1]))
    best = int(np.argmax(results))
    return XGB_GRID[best], results[best]


def run_tags() -> dict[str, str]:
    """Which code and which data produced this run."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()

    tags = {"git_commit": git("rev-parse", "HEAD"), "uncommitted_changes": str(bool(git("status", "--porcelain")))}
    for name in ("train", "valid"):
        tags[f"{name}_sha256"] = hashlib.sha256((DATA / f"snapshots_{name}.parquet").read_bytes()).hexdigest()[:16]
    return tags


def log_calibration(labels: np.ndarray, probs: np.ndarray, title: str) -> None:
    bins = calibration_table(labels, probs)
    top = max(bins["predicted"].max(), bins["actual"].max()) * 1.05
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, top], [0, top], "--", color="gray", label="perfect")
    ax.plot(bins["predicted"], bins["actual"], "o-", label=title)
    ax.set(xlabel="Predicted chance of a recall", ylabel="Actual share recalled", title="Calibration on validation")
    ax.legend()
    mlflow.log_figure(fig, "calibration.png")
    plt.close(fig)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "calibration.csv"
        bins.write_csv(path)
        mlflow.log_artifact(str(path))


def main() -> None:
    train = pl.read_parquet(DATA / "snapshots_train.parquet")
    valid = pl.read_parquet(DATA / "snapshots_valid.parquet")
    y_train, y_valid = train["label"].to_numpy(), valid["label"].to_numpy()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("recall-baselines")
    tags = run_tags()

    # name: (scores on validation, fitted model or None, params)
    runs = {
        "rank_by_complaints": (valid["complaints_12m"].to_numpy().astype(float), None, {}),
        "rank_by_newest": (-valid["vehicle_age"].to_numpy().astype(float), None, {}),
    }
    for set_name, features in FEATURE_SETS.items():
        for kind in ("logistic", "xgboost"):
            params, tuning_score = tune_xgboost(train, features) if kind == "xgboost" else ({"C": 1.0}, None)
            model = make_model(kind, features, **params).fit(model_inputs(train, features), y_train)
            scores = model.predict_proba(model_inputs(valid, features))[:, 1]
            logged = {**params, "features": ",".join(features)}
            if tuning_score is not None:
                logged["tuning_pr_auc"] = round(tuning_score, 4)
            runs[f"{kind}_{set_name}"] = (scores, model, logged)

    boot = bootstrap_pr_auc(valid, {name: run[0] for name, run in runs.items()})
    rows = []
    for name, (scores, model, params) in runs.items():
        metrics = ranking_metrics(valid, scores)
        metrics["pr_auc_low"], metrics["pr_auc_high"] = map(float, np.percentile(boot[name], [2.5, 97.5]))
        with mlflow.start_run(run_name=name, tags=tags):
            mlflow.log_params({"seed": SEED, "train_rows": train.height, "valid_rows": valid.height, **params})
            if model is not None:
                metrics |= calibration_metrics(y_valid, scores)
                log_calibration(y_valid, scores, name)
                inputs = model_inputs(valid, params["features"].split(","))
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    signature=infer_signature(inputs, model.predict(inputs)),
                    pip_requirements=REQUIREMENTS,
                    skops_trusted_types=TRUSTED_TYPES,
                )
            mlflow.log_metrics({f"valid_{k}": v for k, v in metrics.items() if not np.isnan(v)})
        rows.append({"model": name, **metrics})

    print(f"Validation: {valid.height:,} rows, {y_valid.mean():.1%} recalled\n")
    print(f"| Model | PR-AUC (95% range) | Precision at {TOP_K} | Recalls caught | Lead days | Calibration error |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        error = f"{r['calibration_error']:.3f}" if "calibration_error" in r else "n/a"
        print(
            f"| {r['model']} | {r['pr_auc']:.3f} ({r['pr_auc_low']:.3f} to {r['pr_auc_high']:.3f}) "
            f"| {r[f'precision_at_{TOP_K}']:.0%} | {r[f'recall_at_{TOP_K}']:.0%} | {r['median_lead_days']:.0f} | {error} |"
        )
    for kind in ("logistic", "xgboost"):
        gain = boot[f"{kind}_history_and_complaints"] - boot[f"{kind}_history"]
        low, high = np.percentile(gain, [2.5, 97.5])
        print(f"\nPR-AUC gain from complaints ({kind}): {gain.mean():+.3f} (95% range {low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main()
