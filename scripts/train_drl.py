"""Train DQN traffic-light control; --gui shows actual learning in SUMO."""

import argparse
import json
import signal
import torch
from traffic_vision.learning import DQN
from traffic_vision.sumo_control import Junction
from traffic_vision.training_trace import start_run, write_event
from scripts.export_replay import export


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--output", default="outputs/drl")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    output = start_run(args.output, vars(args))
    trace = (output / "transitions.jsonl").open("w")
    agent = DQN()
    env = Junction(output, args.gui)
    records = []
    try:
        for episode in range(args.episodes):
            state = env.reset(
                42 + episode,
                f"train_{episode+1}.xml" if episode in (0, args.episodes - 1) else None,
            )
            epsilon = max(0.05, 1 - episode / max(1, args.episodes - 1))
            reward_sum = 0
            done = False
            while not done:
                action = agent.action(state, epsilon)
                next_state, reward, done = env.step(action)
                loss = agent.learn(state, action, reward, next_state, done)
                write_event(
                    trace,
                    phase="training",
                    episode=episode + 1,
                    seed=42 + episode,
                    time=env.connection.simulation.getTime(),
                    state=state.tolist(),
                    action=action,
                    reward=reward,
                    next_state=next_state.tolist(),
                    done=done,
                    epsilon=epsilon,
                    loss=loss,
                )
                state = next_state
                reward_sum += reward
                if env.gui:
                    env.message(
                        f'TRAIN episode={episode+1} epsilon={epsilon:.2f} reward={reward_sum:.1f} loss={loss} green={"NS" if action==0 else "EW"}'
                    )
            records.append(
                dict(
                    episode=episode + 1,
                    reward=reward_sum,
                    queue_seconds=env.queue_seconds,
                    arrived=env.arrived,
                )
            )
            print(records[-1], flush=True)
            torch.save(
                agent.net.state_dict(), output / f"dqn_episode_{episode+1:04d}.pt"
            )
            torch.save(agent.net.state_dict(), output / "dqn.pt")
            (output / "training.json").write_text(json.dumps(records, indent=2))
        evaluations = []
        for seed in (1001, 1002, 1003):
            for policy in ("fixed", "dqn"):
                state = env.reset(seed, f"{policy}.xml" if seed == 1001 else None)
                env.message(f"EVALUATION {policy} seed={seed}")
                done = False
                step = 0
                while not done:
                    action = (
                        (step // 3) % 2 if policy == "fixed" else agent.action(state)
                    )
                    next_state, reward, done = env.step(action)
                    write_event(
                        trace,
                        phase="evaluation",
                        policy=policy,
                        seed=seed,
                        state=state.tolist(),
                        time=env.connection.simulation.getTime(),
                        action=action,
                        reward=reward,
                        next_state=next_state.tolist(),
                        done=done,
                    )
                    state = next_state
                    step += 1
                evaluations.append(
                    dict(
                        seed=seed,
                        policy=policy,
                        queue_seconds=env.queue_seconds,
                        arrived=env.arrived,
                    )
                )
                env.message(f"EVALUATION {evaluations[-1]}")
        (output / "evaluation.json").write_text(json.dumps(evaluations, indent=2))
    finally:
        trace.close()
        env.close()
    export(output)


if __name__ == "__main__":
    main()
