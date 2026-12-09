import numpy as np
import pandas as pd
import pytest

from traffic_vision.forecasting import _episode_scores, evaluate_sensor, predict_latest, quality_report


def test_episode_f1_matches_overlapping_events_once():
    actual = np.array([0, 1, 1, 0, 0, 1, 1, 0], dtype=bool)
    predicted = np.array([0, 1, 0, 0, 0, 0, 1, 0], dtype=bool)
    assert _episode_scores(actual, predicted)["f1"] == 1.0


def test_training_does_not_see_test_targets():
    index = pd.date_range("2020-01-01", periods=240, freq="5min")
    values = 45 + np.sin(np.arange(240) / 8) * 10
    data = pd.DataFrame({"sensor_a": values}, index=index)
    initial = evaluate_sensor(data, "sensor_a")
    changed = data.copy()
    changed.iloc[200:, 0] = 10.0
    after = evaluate_sensor(changed, "sensor_a")
    assert initial.model["weights"] == after.model["weights"]
    assert set(initial.metrics["horizon"]) == {"15min", "30min", "60min"}
    assert initial.split["test_start"] == initial.split["validation_end"]
    assert set(predict_latest(data, initial)) == {"15min", "30min", "60min"}
    assert "weekday_peak_07_10_16_19" in initial.diagnostics["periods"]


def test_missing_readings_and_irregular_time_are_reported():
    index = pd.date_range("2020-01-01", periods=130, freq="5min")
    data = pd.DataFrame({"sensor_a": np.full(130, 40.0)}, index=index)
    data.iloc[0, 0] = 0
    data.iloc[1, 0] = np.nan
    assert quality_report(data).loc["sensor_a", "missing_pct"] > 0
    with pytest.raises(ValueError, match="five-minute"):
        evaluate_sensor(data.drop(data.index[20]), "sensor_a")
