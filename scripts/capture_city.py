"""Build a compact web replay from recorded or newly generated city traffic."""

import argparse
import gzip
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import torch
import numpy as np

from scripts.run_supervisor import load_models
from scripts.train_blockage import network, windows
from traffic_vision.city import simulate, observations
from traffic_vision.violation_ml import classify, MODEL
from traffic_vision.supervisor import checkpoint
from traffic_vision.traffic_analyst import Analyst


def export(
    folder, target, seed, volume, duration, fast, red, stress=False, city_forecast=False
):
    torch.set_num_threads(1)
    x, truth, blocks = observations(folder, 5400)
    path = checkpoint("outputs/blockage", "results.json")
    net = network()
    net.load_state_dict(torch.load(path.with_name("blockage.pt"), weights_only=True))
    report = json.loads(path.read_text())
    predictions = net(torch.from_numpy(windows(x)[116:])).sigmoid().detach().numpy()
    risk = (predictions >= np.array(report["thresholds"])).astype(int)
    forecast_dir = "outputs/forecast_stress/paired"
    policy, model = load_models(
        (
            argparse.Namespace(dl=forecast_dir, drl=forecast_dir)
            if city_forecast
            else argparse.Namespace(
                dl="outputs/dl", drl="outputs/analyst_comparison/longer"
            )
        ),
        [],
        [],
    )
    if model is None or policy is None:
        raise RuntimeError("Missing forecast models")
    readings = []
    agents = [Analyst() for _ in range(36)]
    for part in x.reshape(18, 10, 36, 5):
        weights = part[:, :, 1]
        speeds = (
            (part[:, :, 0] * weights).sum(0)
            / weights.sum(0).clip(min=0.00001)
            * 14
            * 2.236936
        )
        if np.any(weights.sum(0) == 0):
            raise ValueError("Incomplete city readings")
        batch = []
        for agent, speed in zip(agents, speeds):
            row = agent.analyze(float(speed), policy, model)
            batch.append(
                {
                    k: row[k]
                    for k in (
                        "observed",
                        "change",
                        "mode",
                        "selected",
                        "forecast",
                        "baseline",
                    )
                }
            )
        readings.append(batch)
    frames, ids = [], {}
    for _, step in ET.iterparse(folder / "cars.xml"):
        if step.tag != "timestep":
            continue
        if (int(float(step.get("time"))) - 3599) % 2:
            step.clear()
            continue
        cars = []
        for v in step:
            cars.append(
                [
                    ids.setdefault(v.get("id"), len(ids)),
                    float(v.get("x")) - 480,
                    480 - float(v.get("y")),
                    float(v.get("speed")),
                    int(float(v.get("angle"))),
                ]
            )
        frames.append([None, cars])
        step.clear()
    if len(frames) != 901:
        raise ValueError("Incomplete replay")
    for b in blocks:
        b["id"] = ids.get(b.pop("vehicle"))
    for _, cars in frames:
        for car in cars:
            car[1] = round(car[1], 1)
            car[2] = round(car[2], 1)
    path = MODEL.with_name("stress_model.json") if stress else MODEL
    model = json.loads(path.read_text())
    cases = classify(frames, model)
    payload = dict(
        seed=seed,
        city_forecast=city_forecast,
        violation_ml=model["version"],
        frames=frames,
        readings=readings,
        cases=cases,
        blocks=blocks,
        risk=risk.tolist(),
        truth=truth[119:].astype(int).tolist(),
        evaluation=report["test"],
        settings=dict(volume=volume, duration=duration, fast=fast, red=red),
    )
    target.write_bytes(
        gzip.compress(
            json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(),
            compresslevel=2,
        )
    )
    print(
        target, len(blocks), len(cases), risk.sum((0, 1)), truth[119:].sum(), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("target", type=Path)
    p.add_argument("--volume", type=int, default=100)
    p.add_argument("--duration", type=int, default=120)
    p.add_argument("--fast", type=int, default=5)
    p.add_argument("--red", type=int, choices=range(31), default=15)
    p.add_argument("--stress-model", action="store_true")
    p.add_argument("--city-forecast", action="store_true")
    p.add_argument("--recording", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.recording or Path(tmp)
        if not args.recording:
            simulate(
                folder,
                args.seed,
                args.volume,
                args.duration,
                args.fast,
                record=True,
                red=args.red,
            )
        export(
            folder,
            args.target,
            args.seed,
            args.volume,
            args.duration,
            args.fast,
            args.red,
            args.stress_model,
            args.city_forecast,
        )
