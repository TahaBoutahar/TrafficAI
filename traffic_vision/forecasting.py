"""Chronological traffic-speed forecasting and congestion-episode evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


HORIZONS = (3, 6, 12)  # METR-LA: five-minute samples
LAGS = (0, 1, 2, 3, 6, 12)


def load_speeds(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".h5", ".hdf5"}:
        frame = pd.read_hdf(path)
    else:
        frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index, errors="raise")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("Duplicate timestamps in sensor data")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("No sensor readings found")
    return frame


def quality_report(frame: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame({
        "missing_pct": (frame.isna() | frame.eq(0)).mean() * 100,
        "nonzero_samples": frame.gt(0).sum(),
        "distinct_nonzero_values": frame.where(frame.gt(0)).nunique(),
    }).rename_axis("sensor")
    report["possibly_frozen"] = (report["distinct_nonzero_values"] <= 1) & (report["nonzero_samples"] > 0)
    return report


def _causal_fill(series: pd.Series, training_median: float) -> pd.Series:
    # Zeros are sensor faults/unknowns, not proof of stationary traffic.
    return series.mask(series.le(0)).ffill().fillna(training_median)


def _features(series: pd.Series) -> pd.DataFrame:
    minute = series.index.hour * 60 + series.index.minute
    angle = 2 * np.pi * minute / 1440
    result = pd.DataFrame(index=series.index)
    for lag in LAGS:
        result[f"lag_{lag}"] = series.shift(lag)
    result["day_sin"] = np.sin(angle)
    result["day_cos"] = np.cos(angle)
    result["weekday"] = series.index.day_of_week / 6
    return result


def _episodes(flags: np.ndarray, min_samples: int) -> np.ndarray:
    result = np.zeros(len(flags), dtype=bool)
    start = None
    for i, flag in enumerate(np.r_[flags, False]):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            if i - start >= min_samples:
                result[start:i] = True
            start = None
    return result


def _episode_ranges(flags: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(int)) == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _episode_scores(observed: np.ndarray, predicted: np.ndarray) -> dict:
    actual_ranges = _episode_ranges(observed)
    predicted_ranges = _episode_ranges(predicted)
    matched = set()
    tp = 0
    for start, end in predicted_ranges:
        for index, (a, b) in enumerate(actual_ranges):
            if index not in matched and start < b and a < end:
                matched.add(index)
                tp += 1
                break
    precision = tp / len(predicted_ranges) if predicted_ranges else 0.0
    recall = tp / len(actual_ranges) if actual_ranges else 0.0
    return {"observed_episodes": len(actual_ranges), "predicted_episodes": len(predicted_ranges),
            "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0}


def _scores(actual: np.ndarray, prediction: np.ndarray) -> dict:
    mask = np.isfinite(actual) & np.isfinite(prediction)
    if not mask.any():
        return {"mae": None, "rmse": None, "samples": 0}
    error = actual[mask] - prediction[mask]
    return {"mae": round(float(np.abs(error).mean()), 3),
            "rmse": round(float(np.sqrt(np.mean(error ** 2))), 3),
            "samples": int(mask.sum())}


@dataclass
class ForecastResult:
    sensor: str
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    quality: dict
    episodes: dict
    split: dict
    model: dict
    diagnostics: dict


def predict_latest(frame: pd.DataFrame, result: ForecastResult) -> dict[str, float]:
    """Forecast from the last available reading with train-fitted parameters."""
    raw = frame[result.sensor].astype(float)
    training_end = result.split["train_end_index"]
    training = raw.iloc[:training_end].where(raw.iloc[:training_end].gt(0)).dropna()
    filled = _causal_fill(raw, float(training.median()))
    latest = _features(filled).iloc[-1].to_numpy(dtype=float)
    center = np.asarray(result.model["center"])
    scale = np.asarray(result.model["scale"])
    features = np.r_[1.0, (latest - center) / scale]
    return {horizon: round(float(max(0, features @ np.asarray(weights))), 2)
            for horizon, weights in result.model["weights"].items()}


def evaluate_sensor(frame: pd.DataFrame, sensor: str, *, threshold_mph: float = 35.0,
                    min_duration_minutes: int = 15, train_fraction: float = 0.7,
                    validation_fraction: float = 0.1) -> ForecastResult:
    if sensor not in frame.columns:
        raise KeyError(f"Unknown sensor: {sensor}")
    if len(frame) < 120:
        raise ValueError("At least 120 five-minute readings are required")
    gaps = frame.index.to_series().diff().dropna()
    if not gaps.eq(pd.Timedelta(minutes=5)).all():
        raise ValueError("Sensor timestamps must be continuous five-minute intervals")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 - train_fraction):
        raise ValueError("Invalid chronological split fractions")
    raw = frame[sensor].astype(float)
    n = len(raw)
    train_end, val_end = int(n * train_fraction), int(n * (train_fraction + validation_fraction))
    train_valid = raw.iloc[:train_end].where(raw.iloc[:train_end].gt(0)).dropna()
    if train_valid.empty:
        raise ValueError("Training portion has no valid speeds")
    filled = _causal_fill(raw, float(train_valid.median()))
    x_all = _features(filled)
    feature_names = list(x_all.columns)
    x = x_all.to_numpy(dtype=float)
    valid_feature = np.isfinite(x).all(axis=1)
    center = np.nanmean(x[:train_end][valid_feature[:train_end]], axis=0)
    scale = np.nanstd(x[:train_end][valid_feature[:train_end]], axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = (x - center) / scale
    predictions = pd.DataFrame(index=frame.index)
    metric_rows = []
    weights = {}
    for steps in HORIZONS:
        target = raw.shift(-steps).to_numpy(dtype=float)
        observed = np.isfinite(target) & (target > 0)
        train_mask = valid_feature & observed & (np.arange(n) + steps < train_end)
        if train_mask.sum() < len(feature_names) + 1:
            raise ValueError("Insufficient valid training examples")
        train_x = np.column_stack([np.ones(train_mask.sum()), standardized[train_mask]])
        train_y = target[train_mask]
        penalty = np.eye(train_x.shape[1]) * 10.0
        penalty[0, 0] = 0
        coefficients = np.linalg.solve(train_x.T @ train_x + penalty, train_x.T @ train_y)
        forecast = np.full(n, np.nan)
        forecast[valid_feature] = np.maximum(
            0, np.column_stack([np.ones(valid_feature.sum()), standardized[valid_feature]]) @ coefficients
        )
        baseline = filled.to_numpy(dtype=float).copy()
        label = f"{steps * 5}min"
        predictions[f"actual_{label}"] = target
        predictions[f"baseline_{label}"] = baseline
        predictions[f"model_{label}"] = forecast
        test_mask = observed & valid_feature & (np.arange(n) >= val_end) & (np.arange(n) + steps < n)
        for name, values in (("persistence", baseline), ("ridge_lags", forecast)):
            scores = _scores(target[test_mask], values[test_mask])
            metric_rows.append({"horizon": label, "model": name, **scores})
        weights[label] = coefficients.tolist()
    min_samples = max(1, int(np.ceil(min_duration_minutes / 5)))
    actual = predictions["actual_15min"].to_numpy()
    predicted = predictions["model_15min"].to_numpy()
    positions = np.arange(n)
    valid_target = np.isfinite(actual) & (actual > 0)
    validation = (positions >= train_end) & (positions + 3 < val_end) & valid_target
    observed_validation = _episodes((actual < threshold_mph) & validation, min_samples)
    candidates = np.arange(max(5, threshold_mph - 10), min(70, threshold_mph + 10.1), 2.5)
    selected_threshold = float(max(candidates, key=lambda candidate: _episode_scores(
        observed_validation, _episodes((predicted < candidate) & validation, min_samples)
    )["f1"]))
    test = (positions >= val_end) & (positions + 3 < n) & valid_target
    observed_ep = _episodes((actual < threshold_mph) & test, min_samples)
    predicted_ep = _episodes((predicted < selected_threshold) & test, min_samples)
    episode_scores = _episode_scores(observed_ep, predicted_ep)
    episodes = {"threshold_mph": threshold_mph, "min_duration_minutes": min_duration_minutes,
                "prediction_threshold_mph": selected_threshold,
                "observed_samples": int(observed_ep.sum()), "predicted_samples": int(predicted_ep.sum()),
                **episode_scores}
    predictions["observed_congestion_15min"] = observed_ep
    predictions["predicted_congestion_15min"] = predicted_ep
    # All diagnostics use the same held-out timestamps as the horizon metrics.
    test_start = frame.index[val_end]
    horizon = "60min"
    actual_60 = predictions[f"actual_{horizon}"].to_numpy(dtype=float)
    forecast_60 = predictions[f"model_{horizon}"].to_numpy(dtype=float)
    valid_60 = (positions >= val_end) & (positions + 12 < n) & np.isfinite(actual_60) & (actual_60 > 0)
    hour = frame.index.hour.to_numpy()
    weekday = frame.index.day_of_week.to_numpy() < 5
    segments = {
        "weekday_peak_07_10_16_19": valid_60 & weekday & (((hour >= 7) & (hour < 10)) | ((hour >= 16) & (hour < 19))),
        "other_weekday": valid_60 & weekday & ~(((hour >= 7) & (hour < 10)) | ((hour >= 16) & (hour < 19))),
        "weekend": valid_60 & ~weekday,
    }
    periods = {name: _scores(actual_60[mask], forecast_60[mask]) for name, mask in segments.items()}
    errors = np.where(valid_60, np.abs(actual_60 - forecast_60), np.nan)
    # Choose non-overlapping one-hour windows with the largest average errors.
    window_rows = []
    for start in range(val_end, n - 12, 12):
        chunk = errors[start:start + 12]
        finite = chunk[np.isfinite(chunk)]
        if len(finite) >= 6:
            window_rows.append((float(finite.mean()), start))
    atypical = []
    for mean_error, start in sorted(window_rows, reverse=True)[:5]:
        atypical.append({"start": str(frame.index[start]), "end": str(frame.index[start + 11]),
                         "mae_mph": round(mean_error, 3), "interpretation": "high forecast error; cause unknown"})
    diagnostics = {"horizon": horizon, "periods": periods, "five_high_error_windows": atypical,
                   "holiday_analysis": "Unavailable: METR-LA contains no holiday or incident labels."}
    return ForecastResult(sensor, predictions, pd.DataFrame(metric_rows),
                          quality_report(frame).loc[sensor].to_dict(), episodes,
                          {"train_end_index": train_end, "train_end": str(frame.index[train_end]),
                           "validation_end": str(frame.index[val_end]),
                           "test_start": str(test_start)},
                          {"features": feature_names, "center": center.tolist(),
                           "scale": scale.tolist(), "weights": weights}, diagnostics)


def export_result(result: ForecastResult, directory: str | Path) -> None:
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(destination / "predictions.csv")
    result.metrics.to_csv(destination / "metrics.csv", index=False)
    (destination / "evaluation.json").write_text(json.dumps({
        "sensor": result.sensor, "quality": result.quality, "episodes": result.episodes,
        "split": result.split, "model": result.model, "diagnostics": result.diagnostics,
    }, indent=2), encoding="utf-8")
