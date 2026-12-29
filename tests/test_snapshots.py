from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.features.build_snapshots import (
    KEYS,
    add_label,
    build_snapshots,
    clean_complaints,
    clean_recalls,
    quarter_ends,
    snapshot_features,
)
from src.features.snapshot_split import split_snapshots

SNAPSHOT = date(2023, 6, 30)


def complaint(odino, received=20230601, **changes):
    row = {
        "ODINO": odino, "MAKETXT": "FORD", "MODELTXT": "F-250 SD", "YEARTXT": 2019,
        "LDATE": received, "CRASH": "N", "FIRE": "N", "INJURED": 0, "DEATHS": 0,
        "COMPDESC": "STEERING", "PROD_TYPE": "V",
    }
    return row | changes


def recall(campaign, received="20230901", **changes):
    row = {
        "CAMPNO": campaign, "MAKETXT": "Ford", "MODELTXT": "F-250 SD", "YEARTXT": "2019",
        "RCDATE": received, "RCLTYPECD": "V",
    }
    return row | changes


def complaints(*rows):
    return clean_complaints(pl.DataFrame(list(rows)))


def recalls(*rows):
    return clean_recalls(pl.DataFrame(list(rows)))


def test_injuries_and_deaths_are_counts_not_yes_no():
    out = complaints(complaint(1, INJURED=2), complaint(2, DEATHS=1), complaint(3))
    assert out["injury"].sum() == 1
    assert out["death"].sum() == 1


def test_one_complaint_about_two_components_counts_once():
    out = complaints(complaint(1), complaint(1, COMPDESC="SERVICE BRAKES:PEDALS", CRASH="Y"))
    assert out.height == 1
    assert out["crash"].item()
    assert out["components"].item().to_list() == ["SERVICE BRAKES", "STEERING"]


@pytest.mark.parametrize("bad", [{"YEARTXT": 9999}, {"PROD_TYPE": "T"}, {"MODELTXT": None}, {"YEARTXT": 2030}])
def test_non_vehicles_and_bad_years_are_dropped(bad):
    assert complaints(complaint(1), complaint(2, **bad)).height == 1


def test_complaint_and_recall_names_match():
    assert complaints(complaint(1)).select(KEYS).equals(recalls(recall("23V001")).select(KEYS))


def test_window_edges():
    first_day_in = int((SNAPSHOT - timedelta(days=364)).strftime("%Y%m%d"))
    too_old = int((SNAPSHOT - timedelta(days=365)).strftime("%Y%m%d"))
    c = complaints(*[complaint(i, d) for i, d in enumerate([first_day_in, 20230630, 20230630, too_old, 20230701])])
    out = snapshot_features(c, recalls(recall("23V001")), SNAPSHOT)
    assert out["complaints_12m"].item() == 3
    assert out["complaints_3m"].item() == 2


@pytest.mark.parametrize(
    "days_after, expected",
    [(0, 0), (1, 1), (180, 1), (181, 0)],
)
def test_label_covers_exactly_the_next_180_days(days_after, expected):
    r = recalls(recall("23V001", (SNAPSHOT + timedelta(days=days_after)).strftime("%Y%m%d")))
    features = snapshot_features(complaints(*[complaint(i) for i in range(3)]), r, SNAPSHOT)
    assert add_label(features, r, SNAPSHOT)["label"].item() == expected


def test_no_feature_uses_anything_after_the_snapshot():
    c = complaints(*[complaint(i, 20230101 + i) for i in range(5)], *[complaint(100 + i, 20230801, FIRE="Y") for i in range(9)])
    r = recalls(recall("20V001", "20200101"), recall("23V002", "20230701"))
    with_future = snapshot_features(c, r, SNAPSHOT)
    without_future = snapshot_features(
        c.filter(pl.col("received") <= SNAPSHOT), r.filter(pl.col("recall_date") <= SNAPSHOT), SNAPSHOT
    )
    assert_frame_equal(with_future, without_future, check_row_order=False)
    assert with_future["past_recalls"].item() == 1


def test_snapshots_need_a_full_year_behind_and_180_days_ahead():
    days = [20200101, 20200601, 20200701, 20201201, 20210301, 20210601, 20211231]
    table = build_snapshots(
        complaints(*[complaint(i, d) for i, d in enumerate(days)]),
        recalls(recall("21V001", "20211231")),
    )
    assert table["snapshot"].min() == date(2020, 12, 31)
    assert table["snapshot"].max() == date(2021, 6, 30)


def test_quarter_ends():
    assert quarter_ends(date(2020, 12, 30), date(2021, 4, 1)) == [date(2020, 12, 31), date(2021, 3, 31)]


def test_split_rejects_sets_without_a_gap():
    table = pl.DataFrame({"snapshot": [date(2023, 6, 30), date(2023, 9, 30)], "label": [0, 1]})
    with pytest.raises(ValueError, match="overlap"):
        split_snapshots(table, {
            "train": (date(2023, 6, 30), date(2023, 6, 30)),
            "valid": (date(2023, 9, 30), date(2023, 9, 30)),
        })
