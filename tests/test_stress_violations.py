import json
import pytest

torch = pytest.importorskip("torch")
import numpy as np
from scripts.train_stress import evaluate
from traffic_vision.violation_ml import features, MODEL, network, KINDS


def test_variable_green_and_offset():
    old = (1, 0, -10, 5, 180)
    new = (1, 0, 0, 5, 180)
    # North-south green starts at second 7, yellow starts at 37, red at 40.
    for t in (39, 40, 41):
        x = dict(features(old, new, t, 275, 45, {"J4": (30, 52, 7)}))
        assert x["red_light"][-1] == pytest.approx((t - 40) / 10)


def test_missing_positives_reduce_recall():
    m = evaluate(np.array([0.9, 0.1]), torch.tensor([1.0, 0.0]), 2, 0.5)
    assert m["hits"] == 1 and m["misses"] == 2 and m["f1"] == 0.5


def test_experiment_weights_and_scores():
    report = json.loads(MODEL.with_name("stress_model.json").read_text())
    seeds = sum(report["split"].values(), [])
    assert len(set(seeds)) == len(seeds) == 28
    for k in KINDS:
        item = report[k]
        network().load_state_dict(
            {a: torch.tensor(v) for a, v in item["weights"].items()}
        )
        assert len(item["validation_f1"]) == 21
        for field in ("baseline", "tuned", "test"):
            m = item[field]
            assert m["misses"] >= m["unobserved_or_filtered"]
            tp = m["hits"]
            assert m["f1"] == pytest.approx(
                2 * tp / (2 * tp + m["misses"] + m["false_alerts"])
            )
