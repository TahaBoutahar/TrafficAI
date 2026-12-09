"""Evaluate a reproducible selection of sensors on the same chronological split."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from traffic_vision.forecasting import evaluate_sensor, load_speeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/raw/METR-LA.csv")
    parser.add_argument("--sensors", type=int, default=10, help="First N sensor IDs, in file order")
    parser.add_argument("--output", default="outputs/forecast/network_metrics.csv")
    args = parser.parse_args()
    data = load_speeds(args.data)
    if args.sensors < 1:
        parser.error("--sensors must be positive")
    rows = []
    for sensor in data.columns[:args.sensors]:
        result = evaluate_sensor(data, str(sensor))
        for metric in result.metrics.to_dict("records"):
            rows.append({"sensor": sensor, **metric})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).groupby(["horizon", "model"])[["mae", "rmse"]].mean().round(3))
    print(f"Per-sensor metrics saved to {output}")


if __name__ == "__main__":
    main()
