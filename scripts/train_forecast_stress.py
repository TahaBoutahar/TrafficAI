"""Paired speed forecasting on independent SUMO cities. All internal speeds are mph."""

import copy
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from scripts.forecast_stress_data import ROOT, SPLIT
from traffic_vision.learning import SpeedLSTM, DQN
from traffic_vision.traffic_analyst import digest
from traffic_vision.city import ROADS

STEPS = (3, 6, 12)
OUT = ROOT / "paired"


def load(part, condition="noisy"):
    inputs, targets, masks = [], [], []
    for seed in SPLIT[part]:
        with np.load(ROOT / str(seed) / "speeds.npz") as d:
            inputs.append(d[condition])
            targets.append(d["clean"])
            masks.append(d["valid"])
    x, y, valid = [
        torch.from_numpy(np.concatenate(items)) for items in (inputs, targets, masks)
    ]
    idx = torch.arange(11, x.shape[1] - 3)[:, None] + torch.tensor(STEPS)
    ids = idx.clamp_max(x.shape[1] - 1)
    return x, y[:, ids], valid[:, ids] & (idx < x.shape[1])


def predict(model, x):
    windows = x.unfold(1, 12, 1)[:, :-3]
    return (model(windows.reshape(-1, 12, 1) / 40) * 40).reshape(len(x), -1, 3)


def mae(pred, y, mask):
    return ((pred - y).abs() * mask).sum((0, 1)) / mask.sum((0, 1))


def fit_dl(train, val, initial=None, out=OUT):
    model = SpeedLSTM()
    if initial is not None:
        model.load_state_dict(initial)
    opt = torch.optim.Adam(
        model.parameters(), lr=0.0006 if initial is not None else 0.003
    )
    x, y, mask = train
    windows = x.unfold(1, 12, 1)[:, :-3].reshape(-1, 12, 1) / 40
    target = y.reshape(-1, 3)
    valid = mask.reshape(-1, 3)
    curve = []
    for epoch in range(41):
        if epoch:
            for batch in torch.randperm(len(windows)).split(512):
                diff = (40 * model(windows[batch]) - target[batch]).abs()
                loss = diff[valid[batch]].mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
        with torch.no_grad():
            error = mae(predict(model, val[0]), *val[1:]).mean().item()
        curve.append(error)
        if (epoch or initial is None) and error == min(
            curve[int(initial is not None) :]
        ):
            best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    torch.save(best, out / "lstm.pt")
    return model.eval().requires_grad_(False), curve


@torch.no_grad()
def rollout(x, policy, epsilon=0.0):
    # Same state and recursive smoothing as traffic_vision.traffic_analyst.Analyst.
    selected = torch.empty_like(x)
    states, actions = [], []
    for t in range(x.shape[1]):
        now = x[:, t]
        prev = x[:, t - 1] if t else now
        last = selected[:, t - 1] if t else now
        h = x[:, max(0, t - 11) : t + 1]
        avg = selected[:, max(0, t - 12) : t].mean(1) if t else now
        state = (
            torch.stack(
                [
                    now,
                    prev,
                    h.mean(1),
                    h.std(1, unbiased=False),
                    now - prev,
                    h.amin(1),
                    h.amax(1),
                    last,
                    avg,
                ],
                1,
            )
            / 40
        )
        action = (
            policy(state).argmax(1)
            if policy is not None
            else torch.ones(len(x), dtype=torch.long)
        )
        if epsilon:
            action = torch.where(
                torch.rand(len(x)) < epsilon, torch.randint(2, (len(x),)), action
            )
        selected[:, t] = torch.where(action.bool(), (now + last) / 2, now)
        states.append(state)
        actions.append(action)
    return selected, torch.stack(states, 1), torch.stack(actions, 1)


def fit_drl(model, train, val, initial=None, out=OUT, rounds=40):
    agent = DQN()
    if initial is not None:
        agent.net.load_state_dict(initial)
        agent.target.load_state_dict(initial)
        agent.optimizer.param_groups[0]["lr"] = 0.00015
    x, y, mask = train
    direct = predict(model, x)
    curve = []
    memory = []
    for epoch in range(rounds + 1):
        if epoch:
            selected, s, a = rollout(x, agent.net, max(0.05, 1 - epoch / 34))
            benefit = (direct - y).abs() - (predict(model, selected) - y).abs()
            reward = torch.zeros(len(x), x.shape[1] - 3)
            reward[:, 11:] = (benefit * mask).sum(2) / mask.sum(2).clamp_min(1)
            done = torch.zeros_like(reward)
            done[:, -1] = 1
            memory.append(
                (
                    s[:, :-3].reshape(-1, 9),
                    a[:, :-3].flatten(),
                    reward.flatten(),
                    s[:, 1:-2].reshape(-1, 9),
                    done.flatten(),
                )
            )
            memory = memory[-5:]
            states, actions, rewards, nxt, ends = map(torch.cat, zip(*memory))
            for _ in range(96):
                i = torch.randint(len(states), (256,))
                estimate = agent.net(states[i]).gather(1, actions[i, None]).flatten()
                with torch.no_grad():
                    target = rewards[i] + 0.95 * (1 - ends[i]) * agent.target(
                        nxt[i]
                    ).amax(1)
                loss = nn.functional.smooth_l1_loss(estimate, target)
                agent.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.net.parameters(), 5)
                agent.optimizer.step()
                agent.updates += 1
                if agent.updates % 100 == 0:
                    agent.target.load_state_dict(agent.net.state_dict())
        chosen = rollout(val[0], agent.net)[0]
        error = mae(predict(model, chosen), *val[1:]).mean().item()
        curve.append(error)
        if epoch and error == min(curve[1:]):
            best = copy.deepcopy(agent.net.state_dict())
    agent.net.load_state_dict(best)
    torch.save(
        dict(task="speed_filter_v1", predictor=digest(out / "lstm.pt"), weights=best),
        out / "analyst.pt",
    )
    return agent.net.eval(), curve


def evaluate(model, policy, condition):
    x, y, mask = load("test", condition)
    chosen, _, actions = rollout(x, policy)
    outputs = {
        "dl": predict(model, x),
        "drl": predict(model, chosen),
        "smooth": predict(model, rollout(x, None)[0]),
    }
    n, t, h = mask.nonzero(as_tuple=True)
    rows = pd.DataFrame(
        dict(
            seed=np.array(SPLIT["test"])[n.numpy() // 36],
            road=np.array(ROADS)[n.numpy() % 36],
            minute=(t.numpy() + 12) * 5,
            horizon=np.array(STEPS)[h.numpy()] * 5,
            observed=y[mask].numpy(),
            **{k: v[mask].numpy() for k, v in outputs.items()},
        )
    )
    rows.to_csv(OUT / f"{condition}.csv", index=False)
    errors = rows[list(outputs)].sub(rows.observed, axis=0).abs()
    by_run = errors.groupby([rows.seed, rows.horizon]).mean().groupby(level=0).mean()
    by_run.to_csv(OUT / f"{condition}_per_run.csv")
    summary = errors.groupby(rows.horizon).mean()
    summary["pairs"] = rows.groupby("horizon").size()
    overall = summary[list(outputs)].mean().to_dict()
    diff = by_run.dl - by_run.drl
    # Resample whole runs to preserve dependence across junctions and overlapping horizons.
    draws = (
        np.random.default_rng(42).choice(diff.to_numpy(), (10000, len(diff))).mean(1)
    )
    return dict(
        overall=overall,
        horizons=summary.reset_index().to_dict("records"),
        wins=int((diff > 0).sum()),
        change_interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        runs=by_run.reset_index().to_dict("records"),
        smoothed=float(actions[:, 1:-3].float().mean()),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    OUT.mkdir(parents=True, exist_ok=True)
    train = load("train")
    val = load("validation")
    model, dl = fit_dl(train, val)
    print("DL validation", min(dl), flush=True)
    policy, drl = fit_drl(model, train, val)
    print("DRL validation", min(drl[1:]), flush=True)
    report = dict(split=SPLIT, validation=dict(dl=dl, drl=drl), units="mph")
    for condition in ["noisy", "clean"]:
        report[condition] = evaluate(model, policy, condition)
        print(condition, report[condition], flush=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
