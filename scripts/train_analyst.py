"""Offline DQN training on five-minute SUMO speed histories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from traffic_vision.learning import DQN
from traffic_vision.supervisor import checkpoint
from traffic_vision.traffic_analyst import Analyst, digest, load_predictor
from traffic_vision.training_trace import start_run, write_event


def train(args):
    torch.set_num_threads(1)
    weights = checkpoint(args.dl, "lstm.pt")
    model = load_predictor(weights)
    data = Path(args.data) if args.data else weights.with_name("sensor_speeds.csv")
    frame = pd.read_csv(data, index_col=0, parse_dates=True)
    stop = int(len(frame) * 0.7)
    if (
        stop < 24
        or not np.isfinite(frame.values).all()
        or not (
            frame.index.to_series().diff().iloc[1:] == pd.Timedelta(minutes=5)
        ).all()
    ):
        raise ValueError(
            "Expected consecutive five-minute speed data, at least 35 rows"
        )
    output = start_run(args.output, vars(args), [data, weights])
    agent = DQN()
    with (output / "training.jsonl").open("w") as log:
        for episode in range(args.episodes):
            epsilon = max(0.05, 1 - episode / max(1, args.episodes - 1))
            rewards = []
            for sensor in frame:
                speeds = frame[sensor].to_numpy()[:stop]
                analyst = Analyst()
                for i, speed in enumerate(speeds[:-12]):
                    state = analyst.state(speed)
                    action = agent.action(state, epsilon)
                    analyst.append(speed, action)
                    pred, raw = analyst.forecasts(model)
                    reward = 0.0
                    if pred is not None:
                        target = speeds[i + np.array([3, 6, 12])]
                        reward = float(
                            np.abs(target - raw).mean() - np.abs(target - pred).mean()
                        )
                        rewards.append(reward)
                    next_state = analyst.state(speeds[i + 1])
                    done = i == stop - 13
                    loss = agent.learn(state, action, reward, next_state, done)
                    write_event(
                        log,
                        episode=episode + 1,
                        sensor=sensor,
                        index=i,
                        state=state.tolist(),
                        action=action,
                        epsilon=epsilon,
                        reward=reward,
                        loss=loss,
                        done=done,
                    )
            print(
                episode + 1,
                "mean training MAE reduction (mph)",
                round(np.mean(rewards), 4),
                flush=True,
            )
    torch.save(
        dict(
            task="speed_filter_v1",
            predictor=digest(weights),
            weights=agent.net.state_dict(),
        ),
        output / "analyst.pt",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dl", default="outputs/dl")
    parser.add_argument("--data")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--output", default="outputs/analyst")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    train(args)
