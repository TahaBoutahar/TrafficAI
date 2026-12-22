"""Export matched forecast scores and a separate replay overlay to preserve review IDs."""

import gzip
import json
import numpy as np
import torch
from scripts.context_runs import ROOT, CONTEXT, NETWORKS, TEST, DEMO
from scripts.train_context import recording, episode
from scripts.train_forecast_stress import predict, rollout
from traffic_vision.context_analyst import ContextQ, ACTIONS, errors, select
from traffic_vision.traffic_analyst import digest, load_predictor
from traffic_vision.learning import DQN
from traffic_vision.violations import WEB


@torch.inference_mode()
def compare(city):
    folder = CONTEXT / city
    path = ROOT / city / "tuned/lstm.pt"
    model = load_predictor(path)
    checkpoint = torch.load(folder / "context.pt", weights_only=True)
    original = torch.load(path.with_name("analyst.pt"), weights_only=True)
    assert original["predictor"] == checkpoint["predictor"] == digest(path)
    assert checkpoint["actions"] == ACTIONS
    policy = ContextQ(checkpoint["width"])
    policy.load_state_dict(checkpoint["weights"])
    previous = DQN().net
    previous.load_state_dict(original["weights"])
    runs = []
    for seed in TEST + [DEMO]:
        values, valid = recording(city, seed)
        state, options, target, mask = episode(
            model, (values, valid), checkpoint["prior"]
        )
        values = values[valid.all(1)]
        updated, actions = select(policy, state, options)
        if seed == DEMO:
            run = json.loads(gzip.decompress((WEB / (city + ".gz")).read_bytes()))
            speeds = np.array(
                [[r["observed"] for r in batch] for batch in run["readings"]]
            ).T
            np.testing.assert_allclose(values[:, 18:, 0], speeds, atol=1e-4)
            baseline = np.array(
                [[r["baseline"] for r in batch] for batch in run["readings"][11:]]
            )
            np.testing.assert_allclose(
                options[:, 18:, :, 0].transpose(0, 1), baseline, atol=1e-4
            )
            replay = []
            for t in range(18, 25):
                batch = []
                for i in range(len(values)):
                    _, density, queue, green, avg, phase, near, _, _ = values[
                        i, t + 11
                    ].tolist()
                    batch.append(
                        dict(
                            forecast=updated[i, t].tolist(),
                            strategies=[ACTIONS[k] for k in actions[i, t].tolist()],
                            density=density,
                            queue=queue,
                            phase=int(phase),
                            green=green,
                            near=near,
                            lastError=float(
                                values[i, t + 11, 0] - options[i, t - 3, 0, 0]
                            ),
                        )
                    )
                replay.append(batch)
            continue
        old = predict(model, rollout(values[:, :, 0], previous)[0])
        metrics = dict(
            dl=options[..., 0],
            previous=old,
            fixed=options[..., checkpoint["fixed"]],
            drl=updated,
        )
        by_horizon = {
            k: errors(
                v[:, : old.shape[1]], target[:, : old.shape[1]], mask[:, : old.shape[1]]
            ).tolist()
            for k, v in metrics.items()
        }
        runs.append(
            dict(
                seed=seed,
                pairs=mask.sum((0, 1)).tolist(),
                horizons=by_horizon,
                averages={k: float(np.mean(v)) for k, v in by_horizon.items()},
                counts=torch.bincount(actions[mask], minlength=len(ACTIONS)).tolist(),
            )
        )
    horizons = {
        k: np.mean([r["horizons"][k] for r in runs], 0).tolist() for k in metrics
    }
    avg = {k: float(np.mean(v)) for k, v in horizons.items()}
    wins = sum(r["averages"]["drl"] < r["averages"]["dl"] for r in runs)
    print(city, {k: round(v * 1.609344, 4) for k, v in avg.items()}, wins, flush=True)
    return dict(
        runs=runs,
        horizons=horizons,
        overall=avg,
        wins=wins,
        baseline=ACTIONS[checkpoint["fixed"]],
        replay=replay,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = {city: compare(city) for city in NETWORKS}
    (WEB / "context_results.json").write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":"))
    )
