"""Compare two generations of violation classifiers on identical noisy observations."""

import json
from copy import deepcopy
import numpy as np
import torch
from scripts.stress_data import ROOT, SPLIT
from scripts.train_violations import metrics
from traffic_vision.violation_ml import MODEL, KINDS, network


def load(part, k):
    arrays = []
    missing = 0
    for seed in SPLIT[part]:
        path = ROOT / str(seed)
        with np.load(path / "samples.npz") as file:
            arrays.append(file[k])
        missing += json.loads((path / "noise.json").read_text())["missed"][k]
    rows = torch.from_numpy(np.concatenate(arrays))
    return rows[:, :5], rows[:, 5], missing


def evaluate(scores, y, missing, threshold):
    # Unobserved positives are false negatives at every allowed threshold.
    m = metrics(
        np.append(scores, np.zeros(missing)),
        np.append(y.numpy() > 0, np.ones(missing, dtype=bool)),
        threshold,
    )
    m["unobserved_or_filtered"] = missing
    m["samples"] -= missing
    return m


def predict(net, x):
    with torch.no_grad():
        return net(x).flatten().sigmoid().numpy()


def train():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    baseline = json.loads(MODEL.read_text())
    result = dict(version=2, split=SPLIT)
    for k in KINDS:
        x, y, _ = load("train", k)
        vx, vy, vm = load("validation", k)
        net = network()
        opt = torch.optim.Adam(net.parameters(), lr=0.004)
        loss = torch.nn.BCEWithLogitsLoss(
            pos_weight=((len(y) - y.sum()) / y.sum()).sqrt()
        )
        trace = []
        best = -1
        for epoch in range(21):
            if epoch:
                for ids in torch.randperm(len(x)).split(1024):
                    opt.zero_grad()
                    loss(net(x[ids]).flatten(), y[ids]).backward()
                    opt.step()
            scores = predict(net, vx)
            trace.append(evaluate(scores, vy, vm, 0.5)["f1"])
            if epoch:
                # Sort once per epoch to select by validation F1.
                positives = vy.numpy()[np.argsort(-scores)]
                count = np.searchsorted(
                    -np.sort(scores)[::-1], -np.arange(0.05, 0.96, 0.01), side="right"
                )
                f1 = (
                    2
                    * np.r_[0, positives.cumsum()][count]
                    / (count + positives.sum() + vm)
                )
                if f1.max() > best:
                    best = float(f1.max())
                    threshold = (int(f1.argmax()) + 5) / 100
                    chosen = epoch
                    weights = deepcopy(net.state_dict())
        tx, ty, tm = load("test", k)
        net.load_state_dict(weights)
        score = predict(net, tx)
        old = baseline[k]
        net.load_state_dict({a: torch.tensor(v) for a, v in old["weights"].items()})
        before = predict(net, tx)
        vs = predict(net, vx)
        tuned = max(
            [i / 100 for i in range(5, 96)], key=lambda t: evaluate(vs, vy, vm, t)["f1"]
        )
        item = dict(
            threshold=threshold,
            epoch=chosen,
            validation_f1=trace,
            training_samples=len(y),
            tuned_threshold=tuned,
            tuned=evaluate(before, ty, tm, tuned),
            baseline=evaluate(before, ty, tm, old["threshold"]),
            test=evaluate(score, ty, tm, threshold),
        )
        print(k, item, flush=True)
        item["weights"] = {a: v.tolist() for a, v in weights.items()}
        result[k] = item
    (ROOT / "model.json").write_text(json.dumps(result, indent=2))
    for k in KINDS:
        del result[k]["weights"]
    (ROOT / "report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    train()
