"""Observe the SUMO junction. SUMO retains its native signal program."""

import argparse
import json
from pathlib import Path

import torch

from traffic_vision.learning import DQN
from traffic_vision.sumo_control import Junction
from traffic_vision.supervisor import SpeedHistory, candidates, checkpoint
from traffic_vision.traffic_analyst import Analyst, digest, load_predictor
from traffic_vision.training_trace import start_run, write_event


def load_models(args, paths, warnings):
    model = policy = None
    try:
        weights = checkpoint(args.dl, "lstm.pt")
        model = load_predictor(weights)
        paths.append(weights)
        path = checkpoint(args.drl, "analyst.pt")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("task") != "speed_filter_v1" or saved.get("predictor") != digest(
            weights
        ):
            raise ValueError("Retrain the analyst for the selected LSTM")
        net = DQN().net
        net.load_state_dict(saved["weights"])
        policy = net.eval()
        paths.append(path)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        warnings.append(f"{exc}. Showing measured analytics with direct readings.")
    return policy, model


def run(args):
    torch.set_num_threads(1)
    tickets = candidates(args.tickets)
    paths = []
    warnings = []
    policy, model = load_models(args, paths, warnings)
    if args.tickets:
        paths.append(Path(args.tickets))
    output = start_run(args.output, vars(args), paths)
    (output / "review.json").write_text(json.dumps(tickets, indent=2))
    env = Junction(output, args.gui, periods=10)
    history = SpeedHistory()
    analysts = {d: Analyst() for d in "NSEW"}
    try:
        env.reset(42, "positions.xml" if args.record else None, passive=True)
        c = env.connection
        with (output / "analytics.jsonl").open("w") as trace:
            for second in range(1, env.duration + 1):
                c.simulationStep()
                env.arrived += c.simulation.getArrivedNumber()
                env.queue_seconds += sum(
                    c.edge.getLastStepHaltingNumber(d + "in") for d in analysts
                ) + len(c.simulation.getPendingVehicles())
                history.sample(c)
                if second % 300:
                    continue
                if not history.history:
                    analysts = {d: Analyst() for d in analysts}
                    write_event(trace, time=second, approaches={})
                    if args.gui:
                        env.message("Incomplete speed bin. Restarting history.")
                    continue
                rows = {}
                for direction, speed in zip(analysts, history.history[-1]):
                    row = analysts[direction].analyze(float(speed), policy, model)
                    rows[direction] = row
                    if args.gui:
                        prediction = row["forecast"]
                        forecast = (
                            "/".join(f"{x:.1f}" for x in prediction)
                            if prediction
                            else "pending"
                        )
                        env.message(
                            f"{second//60}m {direction} | observed {speed:.1f} mph | SD {row['volatility']:.1f} | {row['mode']} {row['selected']:.1f} | DL +15/30/60 {forecast}"
                        )
                write_event(trace, time=second, approaches=rows)
                print(
                    "ANALYTICS " + json.dumps(dict(minute=second // 60, rows=rows)),
                    flush=True,
                )
        summary = dict(
            arrived=env.arrived,
            queue_seconds=env.queue_seconds,
            analyst=policy is not None,
            predictor=model is not None,
            warnings=warnings,
            reviews=len(tickets),
        )
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(summary)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--tickets")
    parser.add_argument("--dl", default="outputs/dl")
    parser.add_argument("--drl", default="outputs/analyst")
    parser.add_argument("--output", default="outputs/supervisor")
    run(parser.parse_args())
