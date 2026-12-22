"""Two-output neural classifier for current and next 30-second lane blockage."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn

from traffic_vision.city import simulate
from traffic_vision.training_trace import start_run


def windows(x):
    return np.stack(
        [x[i : i + 4].transpose(1, 0, 2).reshape(36, 20) for i in range(len(x) - 3)]
    )


def dataset(pair):
    folder, seed = pair
    x, y, _ = simulate(folder / str(seed), seed, training=True)
    return windows(x)[:-1].reshape(-1, 20), np.stack([y[3:-1], y[4:]], axis=-1).reshape(
        -1, 2
    )


def network():
    return nn.Sequential(
        nn.Linear(20, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 2)
    )


def metrics(pred, true):
    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    return dict(
        hits=tp, false_alerts=fp, misses=fn, f1=2 * tp / max(1, 2 * tp + fp + fn)
    )


def train():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    seeds = list(range(310, 324))
    folder = start_run(
        "outputs/blockage",
        dict(train=seeds[:10], validation=seeds[10:12], test=seeds[12:]),
    )
    with ThreadPoolExecutor(4) as pool:
        samples = list(pool.map(dataset, [(folder, s) for s in seeds]))

    def split(items):
        return [torch.from_numpy(np.concatenate(group)) for group in zip(*items)]

    x, y = split(samples[:10])
    vx, vy = split(samples[10:12])
    tx, ty = split(samples[12:])
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0, 5.0]))
    logs = []
    for epoch in range(35):
        for idx in torch.randperm(len(x)).split(256):
            err = loss(model(x[idx]), y[idx])
            optimizer.zero_grad()
            err.backward()
            optimizer.step()
        logs.append(float(loss(model(vx), vy).detach()))
        if logs[-1] == min(logs):
            torch.save(model.state_dict(), folder / "blockage.pt")
    model.load_state_dict(torch.load(folder / "blockage.pt", weights_only=True))
    scores = model(vx).sigmoid().detach().numpy()
    test = model(tx).sigmoid().detach().numpy()
    thresholds = [
        float(
            max(
                np.arange(0.05, 0.96, 0.025),
                key=lambda z: metrics(scores[:, i] >= z, vy[:, i].numpy() > 0)["f1"],
            )
        )
        for i in range(2)
    ]
    results = [
        metrics(test[:, i] >= thresholds[i], ty[:, i].numpy() > 0) for i in range(2)
    ]
    print(results, flush=True)
    (folder / "results.json").write_text(
        json.dumps(
            dict(thresholds=thresholds, test=results, validation_loss=logs), indent=2
        )
    )


if __name__ == "__main__":
    train()
