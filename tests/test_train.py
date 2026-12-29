from datetime import timedelta
from pathlib import Path

import polars as pl

from src.features.build_snapshots import HORIZON_DAYS, quarter_ends
from src.features.snapshot_split import SPLITS
from src.models.train_models import FEATURE_SETS, model_inputs, tuning_folds


def test_tuning_folds_keep_the_label_gap():
    train = pl.DataFrame({"snapshot": quarter_ends(*SPLITS["train"])})
    fit, check = tuning_folds(train)
    assert fit.height and check.height
    assert fit["snapshot"].max() + timedelta(days=HORIZON_DAYS) < check["snapshot"].min()


def test_label_columns_are_never_features():
    used = {f for features in FEATURE_SETS.values() for f in features}
    assert not used & {"label", "next_recall", "next_campaigns", "snapshot"}


def test_vehicle_without_recalls_is_marked_not_treated_as_just_recalled():
    row = {"vehicle_age": 1, "past_recalls": 0, "complaints_12m": 5, "complaints_3m": 1}
    table = pl.DataFrame([row | {"days_since_recall": None}, row | {"days_since_recall": 0}], schema_overrides={"days_since_recall": pl.Int64})
    out = model_inputs(table, FEATURE_SETS["history"])
    assert out["never_recalled"].tolist() == [1.0, 0.0]
    assert out.notna().all().all()


def test_training_never_opens_the_test_set():
    assert "snapshots_test" not in Path("src/models/train_models.py").read_text(encoding="utf-8")
