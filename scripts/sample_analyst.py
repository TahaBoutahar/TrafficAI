"""Record passive SUMO traffic for paired, repeatable analyst evaluations."""

import argparse
import csv
from pathlib import Path

from traffic_vision.sumo_control import Junction
from traffic_vision.supervisor import SpeedHistory
from traffic_vision.training_trace import start_run


def sample(args):
    output = start_run(args.output, vars(args))
    env = Junction(output, periods=10)
    try:
        tc = env.traci.constants
        with (output / "observations.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "minute", *"NSEW"])
            for seed in args.seeds:
                env.reset(seed, passive=True)
                c = env.connection
                for direction in "NSEW":
                    c.edge.subscribe(
                        direction + "in",
                        (tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_MEAN_SPEED),
                    )
                history = SpeedHistory()
                for second in range(1, env.duration + 1):
                    c.simulationStep()
                    data = c.edge.getAllSubscriptionResults()
                    for i, d in enumerate("NSEW"):
                        edge = data[d + "in"]
                        history.add(
                            i,
                            edge[tc.LAST_STEP_VEHICLE_NUMBER],
                            edge[tc.LAST_STEP_MEAN_SPEED],
                        )
                    if second % 300 == 0:
                        history.finish_bin()
                        if not history.history:
                            raise ValueError(
                                f"Missing speed sample at {seed=} {second=}"
                            )
                        writer.writerow([seed, second // 60, *history.history[-1]])
                stream.flush()
                print(f"Completed seed {seed}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42, 2011, 2012, 2013, 2014, 2015]
    )
    parser.add_argument("--output", default="outputs/analyst_comparison/samples")
    sample(parser.parse_args())
