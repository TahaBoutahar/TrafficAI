"""Train per-city analysts. Validation selects policy and fixed-action baseline."""

import json
import numpy as np
import torch
from scripts.context_runs import CONTEXT, TRAIN, VALID, TEST, DEMO, NETWORKS, ROOT
from scripts.context_data import build
from traffic_vision.context_analyst import ACTIONS, observations, targets, errors, fit
from traffic_vision.traffic_analyst import load_predictor, digest


def recording(city, seed):
    build((city, seed))
    with np.load(CONTEXT / city / str(seed) / "context.npz") as d:
        return torch.from_numpy(d["values"]), torch.from_numpy(d["valid"])


def prior(runs):
    # Site medians from training days only, excluding the current training day.
    x = torch.cat([v[:, :, 0].masked_fill(~mask, float("nan")) for v, mask in runs], 1)
    return x.nanmedian(1).values.nan_to_num(0.0)


def episode(model, run, typical):
    values, valid = run
    ids = valid.all(1)
    x = values[ids]
    return (*observations(model, x, typical[ids]), *targets(x[:, :, 0]))


def train(city):
    torch.manual_seed(19)
    folder = CONTEXT / city
    path = ROOT / city / "tuned/lstm.pt"
    model = load_predictor(path).requires_grad_(False)
    training = [recording(city, s) for s in TRAIN]
    typical = prior(training)
    episodes = [
        episode(model, r, prior(training[:i] + training[i + 1 :]))
        for i, r in enumerate(training)
    ]
    val = [episode(model, recording(city, s), typical) for s in VALID]
    static = [
        np.mean([errors(o[:, :, :, i], y, m).mean().item() for _, o, y, m in val])
        for i in range(len(ACTIONS))
    ]
    policy, epoch, curve = fit(tuple(torch.cat(parts) for parts in zip(*episodes)), val)
    checkpoint = dict(
        weights=policy.state_dict(),
        predictor=digest(path),
        prior=typical,
        fixed=int(np.argmin(static)),
        width=policy.center.numel(),
        actions=ACTIONS,
    )
    torch.save(checkpoint, folder / "context.pt")
    trace = dict(
        city=city,
        train=TRAIN,
        validation=VALID,
        held_out=TEST,
        replay=DEMO,
        validation_mae_mph=curve,
        epoch=epoch,
        fixed_errors=dict(zip(ACTIONS, static)),
    )
    (folder / "training.json").write_text(json.dumps(trace, indent=2))
    print(
        city,
        "epoch",
        epoch,
        "validation MAE",
        min(curve),
        "fixed",
        min(static),
        "dl",
        static[0],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for city in ("cologne", "ingolstadt", "bologna"):
        train(city)
