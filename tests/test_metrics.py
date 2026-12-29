from datetime import date

import numpy as np
import polars as pl
import pytest

from src.evals.metrics import bootstrap_pr_auc, calibration_metrics, flag_top_k, ranking_metrics


@pytest.fixture
def table():
    q1, q2 = date(2024, 3, 31), date(2024, 6, 30)
    return pl.DataFrame({
        "snapshot": [q1, q1, q1, q2, q2, q2],
        "make": ["A", "B", "C", "A", "B", "C"],
        "model": ["X"] * 6,
        "year": [2020] * 6,
        "label": [1, 0, 0, 0, 1, 1],
        "next_recall": [date(2024, 4, 10), None, None, None, date(2024, 7, 30), date(2024, 9, 1)],
    })


def test_top_k_is_picked_inside_each_quarter(table):
    # Every Q2 score beats every Q1 score, yet both quarters get one flag.
    flagged = flag_top_k(table, np.array([0.3, 0.2, 0.1, 0.7, 0.9, 0.8]), k=1)
    assert flagged["make"].to_list() == ["A", "B"]


def test_ranking_metrics_by_hand(table):
    out = ranking_metrics(table, np.array([0.3, 0.2, 0.1, 0.7, 0.9, 0.8]), k=1)
    assert out["precision_at_1"] == 1.0
    assert out["recall_at_1"] == pytest.approx(2 / 3)
    assert out["median_lead_days"] == 20  # 10 and 30 days


def test_ties_do_not_favor_positives(table):
    out = ranking_metrics(table, np.zeros(6), k=1)
    assert out["precision_at_1"] == 0.5  # A comes first by name in both quarters


def test_calibration():
    labels = np.array([0, 1] * 50)
    assert calibration_metrics(labels, np.full(100, 0.5))["calibration_error"] == pytest.approx(0)
    assert calibration_metrics(labels, np.full(100, 0.9))["calibration_error"] == pytest.approx(0.4)


def test_bootstrap_is_repeatable_and_paired(table):
    s = np.array([0.3, 0.2, 0.1, 0.7, 0.9, 0.8])
    a = bootstrap_pr_auc(table, {"one": s, "same": s}, rounds=20)
    b = bootstrap_pr_auc(table, {"one": s}, rounds=20)
    np.testing.assert_array_equal(a["one"], a["same"])
    np.testing.assert_array_equal(a["one"], b["one"])
