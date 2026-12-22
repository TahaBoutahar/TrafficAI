"""Continue the city DQNs with frozen LSTMs. Keep all original checkpoints."""

import json
import shutil
import torch
import numpy as np
from scripts.analyst_runs import EXTRA_TRAIN, EXTRA_VAL, FRESH
from scripts.network_runs import ROOT, NETWORKS, SPLIT
from scripts.train_forecast_stress import STEPS, fit_drl
from traffic_vision.traffic_analyst import load_predictor, digest

ROUNDS = 120


def batch(city, seeds):
    arrays = []
    for seed in seeds:
        folder = ROOT / city / str(seed)
        if seed in sum(SPLIT.values(), []):
            with np.load(folder / "intervals.npz") as f:
                arrays.append(f["speeds"])
        else:
            arrays.append(np.load(folder / "speeds.npy"))
    x = torch.from_numpy(np.concatenate(arrays))
    idx = torch.arange(11, x.shape[1] - 3)[:, None] + torch.tensor(STEPS)
    return (
        x,
        x[:, idx.clamp_max(x.shape[1] - 1)],
        (idx < x.shape[1]).expand(len(x), -1, -1),
    )


def extend(city, expanded=False):
    original = ROOT / city / "tuned"
    out = ROOT / city / ("expanded" if expanded else "longer")
    out.mkdir(exist_ok=True)
    train = SPLIT["train"] + (EXTRA_TRAIN if expanded else [])
    val = SPLIT["validation"] + (EXTRA_VAL if expanded else [])
    assert not (
        set(train) & set(val)
        or set(train + val) & set(FRESH + SPLIT["test"] + SPLIT["demo"])
    )
    shutil.copyfile(original / "lstm.pt", out / "lstm.pt")
    model = load_predictor(out / "lstm.pt").requires_grad_(False)
    initial = torch.load(original / "analyst.pt", weights_only=True)
    assert initial["predictor"] == digest(out / "lstm.pt")
    _, curve = fit_drl(
        model,
        batch(city, train),
        batch(city, val),
        initial["weights"],
        out,
        rounds=ROUNDS,
    )
    chosen = ROUNDS - curve[::-1].index(min(curve[1:]))
    result = dict(
        train=train, validation=val, rounds=ROUNDS, selected=chosen, errors=curve
    )
    (out / "trace.json").write_text(json.dumps(result, indent=2))
    print(city, out.name, curve[0], curve[chosen], chosen, curve[-1], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for city in ["cologne", "bologna", "ingolstadt"]:
        extend(city)
    extend("cologne", True)
