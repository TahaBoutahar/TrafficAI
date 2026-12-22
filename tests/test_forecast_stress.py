import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.train_forecast_stress import rollout, predict
from traffic_vision.traffic_analyst import Analyst
from traffic_vision.learning import SpeedLSTM, DQN


def test_training_policy_matches_dashboard_and_is_causal():
    policy = DQN().net
    model = SpeedLSTM()
    x = torch.arange(36, dtype=torch.float32).reshape(1, -1) % 20
    a = Analyst()
    states = [a.analyze(float(v), policy, model) for v in x[0]]
    chosen = rollout(x, policy)[0]
    np.testing.assert_allclose(chosen[0], [r["selected"] for r in states], atol=1e-5)
    changed = x.clone()
    changed[:, 12:] += 20
    with torch.no_grad():
        torch.testing.assert_close(
            predict(model, chosen)[:, 0],
            predict(model, rollout(changed, policy)[0])[:, 0],
        )


def test_city_comparison():
    report = json.loads(
        (
            Path(__file__).parents[1] / "traffic_vision/web/forecast_stress.json"
        ).read_text()
    )
    seeds = sum(report["split"].values(), [])
    assert len(seeds) == len(set(seeds)) == 28
    for condition in ("clean", "noisy"):
        test = report[condition]
        assert [r["seed"] for r in test["runs"]] == report["split"]["test"]
        assert test["wins"] == sum(r["dl"] > r["drl"] for r in test["runs"])
        assert [h["pairs"] for h in test["horizons"]] == [6336, 5472, 3744]
        for k, v in test["overall"].items():
            assert v == pytest.approx(np.mean([h[k] for h in test["horizons"]]))
            assert v == pytest.approx(np.mean([r[k] for r in test["runs"]]))
