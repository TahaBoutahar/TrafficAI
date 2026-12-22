"""Paired forecast scores on prerecorded SUMO approaches."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from traffic_vision.learning import DQN
from traffic_vision.supervisor import checkpoint
from traffic_vision.traffic_analyst import Analyst, digest, load_predictor
from traffic_vision.training_trace import start_run


def load_policy(path, predictor):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["task"] != "speed_filter_v1" or saved["predictor"] != digest(predictor):
        raise ValueError("Analyst and LSTM checkpoints do not match")
    net = DQN().net
    net.load_state_dict(saved["weights"])
    return net.eval()


def compare(frame, model, policies):
    rows = []
    for seed, data in frame.groupby("seed"):
        if not (data.minute.diff().iloc[1:] == 5).all() or len(data) < 24:
            raise ValueError("Each seed needs consecutive five-minute observations")
        for direction in "NSEW":
            analysts = {name: Analyst() for name in policies}
            speeds = data[direction].to_numpy()
            for t, speed in enumerate(speeds):
                results = {
                    name: analysts[name].analyze(float(speed), policy, model)
                    for name, policy in policies.items()
                }
                if t < 11:
                    continue
                for i, steps in enumerate((3, 6, 12)):
                    if t + steps >= len(data):
                        continue
                    predictions = {
                        name: r["forecast"][i] for name, r in results.items()
                    }
                    predictions["lstm"] = next(iter(results.values()))["baseline"][i]
                    rows.append(
                        dict(
                            seed=seed,
                            direction=direction,
                            minute=data.minute.iloc[t],
                            horizon=steps * 5,
                            observed=speeds[t + steps],
                            **predictions,
                        )
                    )
    return pd.DataFrame(rows)


def main(args):
    torch.set_num_threads(1)
    dl = checkpoint(args.dl, "lstm.pt")
    paths = {
        k: checkpoint(folder, "analyst.pt")
        for k, folder in [("original", args.original), ("longer", args.longer)]
    }
    samples = checkpoint(args.samples, "observations.csv")
    frame = pd.read_csv(samples)
    if not np.isfinite(frame.values).all():
        raise ValueError("Invalid speed data")
    policies = {k: load_policy(p, dl) for k, p in paths.items()}
    forecasts = compare(frame, load_predictor(dl), policies)
    output = start_run(args.output, vars(args), [dl, *paths.values(), samples])
    forecasts.to_csv(output / "forecasts.csv", index=False)
    errors = forecasts[["lstm", *paths]].sub(forecasts.observed, axis=0).abs()
    errors["seed"] = forecasts.seed
    errors["horizon"] = forecasts.horizon
    errors.groupby(["seed", "horizon"]).mean().to_csv(output / "per_seed.csv")
    for name, subset in [
        ("previous", errors[errors.seed == 42]),
        ("fresh", errors[errors.seed != 42]),
    ]:
        metrics = subset.drop(columns="seed").groupby("horizon").mean()
        metrics["pairs"] = subset.groupby("horizon").size()
        metrics.to_csv(output / f"{name}.csv")
        print(name, metrics.to_string(), sep="\n")
        print("Equal-horizon MAE", metrics.drop(columns="pairs").mean().to_dict())
    print(errors.groupby("seed")[["lstm", *paths]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dl", default="outputs/dl")
    parser.add_argument("--original", default="outputs/analyst")
    parser.add_argument("--longer", default="outputs/analyst_comparison/longer")
    parser.add_argument("--samples", default="outputs/analyst_comparison/samples")
    parser.add_argument("--output", default="outputs/analyst_comparison/results")
    main(parser.parse_args())
