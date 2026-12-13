"""Replay saved signal choices in SUMO without training again."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from traffic_vision.sumo_control import Junction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--episode", type=int)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    events = [
        json.loads(line)
        for line in (args.run / "transitions.jsonl").read_text().splitlines()
    ]
    if args.episode:
        groups = [[e for e in events if e.get("episode") == args.episode]]
    else:
        groups = [
            [e for e in events if e.get("policy") == policy and e["seed"] == 1001]
            for policy in ("fixed", "dqn")
        ]
    if any(not group or not group[-1]["done"] for group in groups):
        parser.error("This trace does not contain the requested complete episode.")
    with TemporaryDirectory() as tmp:
        env = Junction(tmp, not args.headless)
        try:
            for group in groups:
                env.reset(group[0]["seed"])
                label = group[0].get("policy", f"Training episode {args.episode}")
                for e in group:
                    state, reward, done = env.step(e["action"])
                    if (
                        state.tolist() != e["next_state"]
                        or abs(reward - e["reward"]) > 1e-6
                        or done != e["done"]
                    ):
                        raise RuntimeError(
                            f"Replay diverged at {e['time']}s. Check SUMO version and scenario."
                        )
                    if env.gui:
                        env.message(
                            f"{label} | {e['time']:.0f}s | green {['NS','EW'][e['action']]} | queue {env.queue_seconds} vehicle-seconds | arrived {env.arrived}"
                        )
                print(label, env.queue_seconds, env.arrived, flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
