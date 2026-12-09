"""CLI for the Eclipse SUMO demonstration scenario."""

from __future__ import annotations

import argparse

from traffic_vision.sumo import SumoScenario, run_sumo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-minutes", type=int, default=720)
    parser.add_argument("--normal-vph", type=int, default=700)
    parser.add_argument("--rush-vph", type=int, default=1900)
    parser.add_argument("--rush-start-minutes", type=int, default=480)
    parser.add_argument("--rush-duration-minutes", type=int, default=120)
    parser.add_argument("--output", default="outputs/sumo_demo")
    args = parser.parse_args()
    scenario = SumoScenario(args.duration_minutes, args.normal_vph, args.rush_vph,
                            args.rush_start_minutes, args.rush_duration_minutes)
    measures, speeds = run_sumo(scenario, args.output)
    print(f"SUMO completed: {len(speeds)} five-minute intervals across {len(speeds.columns)} road edges")
    print(f"Speed training CSV: {args.output}/sensor_speeds.csv")
    print(f"Flow and occupancy CSV: {args.output}/edge_measures.csv")
    print(f"GUI scenario: {args.output}/demo.sumocfg")


if __name__ == "__main__":
    main()
