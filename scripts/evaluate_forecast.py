"""Reproducible command-line evaluation for one METR-LA sensor."""

from __future__ import annotations

import argparse
from pathlib import Path

from traffic_vision.forecasting import evaluate_sensor, export_result, load_speeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/raw/METR-LA.csv")
    parser.add_argument("--sensor", help="Sensor ID (defaults to the first column)")
    parser.add_argument("--output", default="outputs/forecast")
    parser.add_argument("--threshold-mph", type=float, default=35.0)
    parser.add_argument("--duration-minutes", type=int, default=15)
    args = parser.parse_args()
    data = load_speeds(args.data)
    sensor = args.sensor or str(data.columns[0])
    result = evaluate_sensor(data, sensor, threshold_mph=args.threshold_mph,
                             min_duration_minutes=args.duration_minutes)
    export_result(result, Path(args.output))
    print(result.metrics.to_string(index=False))
    print(f"Congestion episode F1: {result.episodes['f1']:.3f}")


if __name__ == "__main__":
    main()
