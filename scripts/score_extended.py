"""Compare policies on matching SUMO speed records, with equal weight per run and horizon."""

import json
import torch
import numpy as np
from scripts.extend_analyst import batch
from scripts.analyst_runs import FRESH
from scripts.network_runs import ROOT, NETWORKS, SPLIT
from scripts.train_forecast_stress import predict, rollout, mae
from traffic_vision.traffic_analyst import digest, load_predictor
from traffic_vision.learning import DQN
from traffic_vision.violations import WEB


@torch.inference_mode()
def compare(city, seeds):
    folder = ROOT / city
    path = folder / "tuned" / "lstm.pt"
    model = load_predictor(path)
    policies = {}
    selected = {}
    for version in ["tuned", "longer"] + (["expanded"] if city == "cologne" else []):
        saved = torch.load(folder / version / "analyst.pt", weights_only=True)
        assert saved["predictor"] == digest(path)
        policy = DQN().net
        policy.load_state_dict(saved["weights"])
        policies[version] = policy.eval()
        if version != "tuned":
            trace = json.loads((folder / version / "trace.json").read_text())
            assert not set(seeds) & set(trace["train"] + trace["validation"])
            selected[version] = trace["selected"]
    records = []
    for seed in seeds:
        x, y, mask = batch(city, [seed])
        direct = predict(model, x)
        variants = {"dl": direct}
        actions = {}
        for key, policy in policies.items():
            seq, _, a = rollout(x, policy)
            variants[key] = predict(model, seq)
            actions[key] = float(a[:, 1:-3].float().mean())
        variants["always"] = predict(model, rollout(x, None)[0])
        errors = {key: mae(p, y, mask).tolist() for key, p in variants.items()}
        means = {key: float(np.mean(v)) for key, v in errors.items()}
        shift = {
            key: float((p - direct)[mask].abs().mean()) for key, p in variants.items()
        }
        records.append(
            dict(
                seed=seed,
                errors=errors,
                means=means,
                smoothed=actions,
                shift=shift,
                pairs=mask.sum((0, 1)).tolist(),
            )
        )
    scores = {}
    for key in records[0]["means"]:
        scores[key] = dict(
            mae=float(np.mean([r["means"][key] for r in records])),
            horizons=np.mean([r["errors"][key] for r in records], axis=0).tolist(),
            shift=float(np.mean([r["shift"][key] for r in records])),
            wins=sum(r["means"][key] < r["means"]["dl"] for r in records),
            beat_current=sum(r["means"][key] < r["means"]["tuned"] for r in records),
        )
    return dict(selected=selected, scores=scores, runs=records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = {}
    for city in NETWORKS:
        fresh = compare(city, FRESH)
        original = compare(city, SPLIT["test"])
        report[city] = dict(fresh=fresh, original=original)
        for name, result in report[city].items():
            scores = result["scores"]
            for k, v in scores.items():
                print(
                    city,
                    name,
                    k,
                    round(v["mae"] * 1.609344, 4),
                    round(100 * (v["mae"] / scores["dl"]["mae"] - 1), 3),
                    v["wins"],
                    v["beat_current"],
                    round(v["shift"] * 1.609344, 3),
                    flush=True,
                )
    (WEB / "analyst_extension.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
