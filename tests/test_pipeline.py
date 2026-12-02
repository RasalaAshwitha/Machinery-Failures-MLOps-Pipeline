"""Fast unit tests for the machinery pipeline (no training required)."""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    SELECTED_FEATURES, SOURCE_COLUMNS, add_engineered_features,
)
from src.monitor_drift import FEATURE_COLUMNS, analyze_drift
from src.model_building import select_champion

CFG = {
    "max_gap_pct": 10.0, "tolerance_pct": 1.0,
    "fallback_if_none_eligible": "smallest_gap",
    "weights": {"model_size_mb": 0.34, "training_time_seconds": 0.33, "prediction_time_ms": 0.33},
}


def _row_df():
    return pd.DataFrame([{c: 1.0 for c in SOURCE_COLUMNS}])


def test_engineered_features_formulas():
    df = add_engineered_features(_row_df())
    assert df["Sensor_Stress_Score"].iloc[0] == pytest.approx(1.0)
    assert df["Error_Activity_Score"].iloc[0] == pytest.approx(1.0)
    # (1 + 1 - 1) / 3
    assert df["Maintenance_Risk_Score"].iloc[0] == pytest.approx(1 / 3)


def test_engineered_features_missing_columns_raises():
    with pytest.raises(ValueError):
        add_engineered_features(pd.DataFrame({"num__Temperature_C": [1.0]}))


def test_selected_feature_count():
    assert len(SELECTED_FEATURES) == 24
    assert len(set(SELECTED_FEATURES)) == 24


def _res(val, gap, size=1.0, train=1.0, pred=1.0):
    return {"validation_pr_auc_pct": val, "pr_auc_gap_pct": gap, "model_size_mb": size,
            "training_time_seconds": train, "prediction_time_ms": pred}


def test_gap_rule_rejects_overfit_model():
    results = {"A": _res(80, 30), "B": _res(70, 2)}
    champion, *_ = select_champion(results, CFG)
    assert champion == "B"
    assert results["A"]["eligible"] is False


def test_cheaper_model_wins_among_finalists():
    results = {"big": _res(75.0, 2, size=5, train=9, pred=9),
               "small": _res(74.5, 2, size=1, train=1, pred=1)}
    champion, *_ = select_champion(results, CFG)
    assert champion == "small"


def test_fallback_uses_smallest_gap():
    results = {"A": _res(80, 30), "B": _res(79, 20)}
    champion, _, fallback, _ = select_champion(results, CFG)
    assert fallback and champion == "B"


def test_drift_detects_shift_and_ignores_identical():
    rng = np.random.RandomState(0)
    ref = pd.DataFrame(rng.normal(0, 1, (2000, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    same = ref.sample(300, random_state=1)
    shifted = same.copy()
    shifted[FEATURE_COLUMNS[:6]] += 2.0
    assert not analyze_drift(ref, same)["dataset_drift_detected"]
    assert analyze_drift(ref, shifted)["dataset_drift_detected"]
