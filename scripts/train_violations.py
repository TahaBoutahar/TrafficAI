"""Train on five traffic seeds, select on one, report on two unseen seeds."""

import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scripts.violation_data import ROOT, SEEDS
from traffic_vision.violation_ml import examples, network, KINDS, MODEL
from traffic_vision.training_trace import start_run


def metrics(scores, y, threshold):
    predicted = scores >= threshold
    tp = int((predicted & y).sum())
    fp = int((predicted & ~y).sum())
    fn = int((~predicted & y).sum())
    return dict(
        samples=len(y),
        hits=tp,
        misses=fn,
        false_alerts=fp,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
    )


def train():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    split = dict(train=SEEDS[:5], validation=SEEDS[5:6], test=SEEDS[6:])
    files = [ROOT / str(seed) / "cars.xml" for seed in SEEDS]
    out = start_run("outputs/violation_training", split, files)
    with ThreadPoolExecutor(3) as pool:
        data = list(pool.map(examples, files))
    result = {"split": split, "version": 1}
    for kind in KINDS:

        def subset(items):
            values = torch.tensor([r for item in items for r in item[kind]])
            return values[:, :-1], values[:, -1]

        x, y = subset(data[:5])
        vx, vy = subset(data[5:6])
        tx, ty = subset(data[6:])
        print(kind, [(len(a), int(a.sum())) for a in (y, vy, ty)], flush=True)
        net = network()
        opt = torch.optim.Adam(net.parameters(), lr=0.008)
        loss = torch.nn.BCEWithLogitsLoss(
            pos_weight=((len(y) - y.sum()) / y.sum()).sqrt()
        )
        log = []
        for epoch in range(18):
            for ids in torch.randperm(len(x)).split(512):
                err = loss(net(x[ids]).flatten(), y[ids])
                opt.zero_grad()
                err.backward()
                opt.step()
            log.append(float(loss(net(vx).flatten(), vy).detach()))
            if log[-1] == min(log):
                weights = {k: v.tolist() for k, v in net.state_dict().items()}
        net.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
        with torch.no_grad():
            val = net(vx).flatten().sigmoid().numpy()
            test = net(tx).flatten().sigmoid().numpy()
        threshold = max(
            [i / 100 for i in range(5, 96)],
            key=lambda t: metrics(val, vy.numpy() > 0, t)["f1"],
        )
        result[kind] = dict(
            weights=weights,
            threshold=threshold,
            validation_loss=log,
            training_samples=len(x),
            test=metrics(test, ty.numpy() > 0, threshold),
        )
        print(kind, result[kind]["test"], flush=True)
    text = json.dumps(result, indent=2)
    (out / "model.json").write_text(text)
    MODEL.write_text(text)


if __name__ == "__main__":
    train()
