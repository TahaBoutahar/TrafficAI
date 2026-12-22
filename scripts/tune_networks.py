"""Warm start the three tasks per city and score untouched runs."""

from copy import deepcopy
import json
import numpy as np
import torch
from scripts.network_runs import ROOT, NETWORKS, SPLIT
from scripts.train_forecast_stress import (
    OUT,
    STEPS,
    fit_dl,
    fit_drl,
    mae,
    predict,
    rollout,
)
from scripts.train_violations import metrics
from traffic_vision.traffic_analyst import load_predictor
from traffic_vision.learning import DQN
from traffic_vision.violation_ml import MODEL, KINDS, network


def read(city, part, key):
    arrays = []
    for seed in SPLIT[part]:
        with np.load(ROOT / city / str(seed) / "intervals.npz") as f:
            arrays.append(f[key])
    return torch.from_numpy(np.concatenate(arrays))


def speed_data(city, part):
    x = read(city, part, "speeds")
    idx = torch.arange(11, x.shape[1] - 3)[:, None] + torch.tensor(STEPS)
    return (
        x,
        x[:, idx.clamp_max(x.shape[1] - 1)],
        (idx < x.shape[1]).expand(len(x), -1, -1),
    )


def forecasts(city, out):
    original = load_predictor(OUT / "lstm.pt")
    old = DQN().net
    old.load_state_dict(torch.load(OUT / "analyst.pt", weights_only=True)["weights"])
    train, val = [speed_data(city, k) for k in ("train", "validation")]
    model, dl = fit_dl(train, val, original.state_dict(), out)
    policy, drl = fit_drl(model, train, val, old.state_dict(), out)
    x, y, mask = speed_data(city, "test")
    with torch.no_grad():
        selected, _, actions = rollout(x, policy)
        inputs = {
            "old_dl": (original, x),
            "old_pair": (original, rollout(x, old)[0]),
            "dl": (model, x),
            "old_policy": (model, rollout(x, old)[0]),
            "drl": (model, selected),
        }
        errors = {
            k: mae(predict(net, seq), y, mask) for k, (net, seq) in inputs.items()
        }
    horizons = [
        dict(
            minutes=h * 5,
            pairs=int(mask[:, :, i].sum()),
            **{k: float(e[i]) for k, e in errors.items()},
        )
        for i, h in enumerate(STEPS)
    ]
    overall = {k: float(e.mean()) for k, e in errors.items()}
    print(city, overall, flush=True)
    return dict(
        overall=overall,
        horizons=horizons,
        validation=dict(dl=dl, drl=drl),
        smoothed=float(actions[:, 1:-3].float().mean()),
        units="mph",
    )


@torch.no_grad()
def score(net, data):
    return net(data[:, :5]).flatten().sigmoid().numpy()


def violations(city, out):
    previous = json.loads(MODEL.with_name("stress_model.json").read_text())
    report = {}
    weights = {}
    for kind in KINDS:
        train, val, test = [
            read(city, part, kind) for part in ("train", "validation", "test")
        ]
        net = network()
        base = previous[kind]
        net.load_state_dict({k: torch.tensor(v) for k, v in base["weights"].items()})
        old = deepcopy(net)
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        y = train[:, 5]
        loss = torch.nn.BCEWithLogitsLoss(
            pos_weight=((len(y) - y.sum()) / y.sum()).sqrt()
        )
        curve = []
        best = -1
        for epoch in range(1, 13):
            for ids in torch.randperm(len(train)).split(2048):
                opt.zero_grad()
                loss(net(train[ids, :5]).flatten(), y[ids]).backward()
                opt.step()
            scores = score(net, val)
            values = [
                (metrics(scores, val[:, 5].numpy() > 0, i / 100)["f1"], i / 100)
                for i in range(5, 96)
            ]
            f, cut = max(values)
            curve.append(f)
            if f > best:
                best = f
                chosen = deepcopy(net.state_dict())
                threshold = cut
        net.load_state_dict(chosen)
        labels = test[:, 5].numpy() > 0
        report[kind] = dict(
            train=len(train),
            validation=curve,
            baseline=metrics(score(old, test), labels, base["threshold"]),
            test=metrics(score(net, test), labels, threshold),
        )
        weights[kind] = dict(
            weights={k: v.tolist() for k, v in chosen.items()}, threshold=threshold
        )
        print(city, kind, report[kind]["test"], flush=True)
    (out / "detectors.json").write_text(json.dumps(weights))
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    for city in NETWORKS:
        torch.manual_seed(42)
        out = ROOT / city / "tuned"
        out.mkdir(exist_ok=True)
        report = dict(
            city=city,
            split=SPLIT,
            forecast=forecasts(city, out),
            violations=violations(city, out),
        )
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
