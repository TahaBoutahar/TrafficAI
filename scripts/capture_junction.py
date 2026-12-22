"""Capture a SUMO junction with matching five-minute analyst outputs."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from scripts.run_supervisor import load_models
from traffic_vision.sumo_control import Junction
from traffic_vision.supervisor import SpeedHistory
from traffic_vision.traffic_analyst import Analyst


from traffic_vision.scenarios import stress_routes, speeding_cases, WAVES


def capture(seed, target, stress=False, volume=100, duration=120, fast=5):
    torch.set_num_threads(1)
    paths, warnings = [], []
    policy, model = load_models(
        argparse.Namespace(dl="outputs/dl", drl="outputs/analyst_comparison/longer"),
        paths,
        warnings,
    )
    if model is None or policy is None:
        raise RuntimeError(str(warnings))
    analysts = {d: Analyst() for d in "NSEW"}
    history = SpeedHistory()
    frames, readings, ids = [], [], {}
    with tempfile.TemporaryDirectory() as work:
        env = Junction(work, periods=6)
        blocks = {}
        if stress:
            stress_routes(env.output / "routes.xml", volume, duration, fast)
        try:
            env.reset(seed, passive=True)
            c, tc = env.connection, env.traci.constants
            for d in analysts:
                c.edge.subscribe(
                    d + "in", (tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_MEAN_SPEED)
                )
            for second in range(1, 5401):
                if second == 3600:
                    c.junction.subscribeContext(
                        "center",
                        tc.CMD_GET_VEHICLE_VARIABLE,
                        180,
                        (tc.VAR_POSITION, tc.VAR_SPEED, tc.VAR_ANGLE),
                    )
                    c.trafficlight.subscribe("center", (tc.TL_RED_YELLOW_GREEN_STATE,))
                c.simulationStep()
                edges = c.edge.getAllSubscriptionResults()
                for i, d in enumerate(analysts):
                    edge = edges[d + "in"]
                    history.add(
                        i,
                        edge[tc.LAST_STEP_VEHICLE_NUMBER],
                        edge[tc.LAST_STEP_MEAN_SPEED],
                    )
                if second % 300 == 0:
                    history.finish_bin()
                    if not history.history:
                        raise RuntimeError("Incomplete observation")
                    batch = []
                    for d, speed in zip(analysts, history.history[-1]):
                        row = analysts[d].analyze(float(speed), policy, model)
                        batch.append(
                            {
                                k: row[k]
                                for k in (
                                    "observed",
                                    "selected",
                                    "mode",
                                    "forecast",
                                    "change",
                                    "volatility",
                                )
                            }
                        )
                    readings.append(batch)
                if second >= 3600:
                    cars = []
                    for key, vehicle in c.junction.getContextSubscriptionResults(
                        "center"
                    ).items():
                        x, y = vehicle[tc.VAR_POSITION]
                        if (
                            key.startswith("breakdown-")
                            and vehicle[tc.VAR_SPEED] < 0.1
                            and c.vehicle.isStopped(key)
                        ):
                            block = blocks.setdefault(
                                key,
                                dict(
                                    start=second - 3600,
                                    direction=key[-1],
                                    id=ids.setdefault(key, len(ids)),
                                ),
                            )
                            block["end"] = second - 3600
                        cars.append(
                            [
                                ids.setdefault(key, len(ids)),
                                round(x - 400, 2),
                                round(400 - y, 2),
                                round(vehicle[tc.VAR_SPEED], 2),
                                round(vehicle[tc.VAR_ANGLE]),
                            ]
                        )
                    light = c.trafficlight.getSubscriptionResults("center")[
                        tc.TL_RED_YELLOW_GREEN_STATE
                    ]
                    frames.append([light[:2], cars])
        finally:
            env.close()
    payload = dict(
        seed=seed,
        stress=stress,
        settings=dict(volume=volume, duration=duration, fast=fast) if stress else {},
        waves=[[max(0, s - 3600), rates] for s, rates in WAVES] if stress else [],
        blocks=list(blocks.values()),
        cases=speeding_cases(frames),
        frames=frames,
        readings=readings,
        models=[p.parent.name for p in paths],
    )
    target.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("target", type=Path)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--volume", type=int, choices=range(50, 151), default=100)
    parser.add_argument("--duration", type=int, choices=range(301), default=120)
    parser.add_argument("--fast", type=int, choices=range(31), default=5)
    args = parser.parse_args()
    capture(args.seed, args.target, args.stress, args.volume, args.duration, args.fast)
