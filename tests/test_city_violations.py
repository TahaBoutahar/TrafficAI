import gzip
import json
from pathlib import Path
import pytest
from traffic_vision.violations import detect, reviews, run_path


def crossing(end):
    frames = [[None, []] for _ in range(end // 2 + 1)]
    for frame, y in zip(frames[-2:], [-11, 3]):
        frame[1].append([28, -1.6, y, 7, 180])
    return detect(frames)


def test_red_light_and_phase_transition():
    assert crossing(50)[0]["type"] == "red_light"
    assert crossing(20) == []
    assert crossing(46) == []


def test_threshold_gap_and_deduplication():
    def frame(speed):
        return [None, [[1, 0, -40, speed, 180]]]

    assert not detect([frame(15), frame(16)])
    assert not detect([frame(16), [None, []], frame(16)])
    assert len(detect([frame(16)] * 4)) == 1


def test_bundled_evidence():
    for key in ("normal", "rush"):
        run = json.loads(gzip.decompress(run_path(key).read_bytes()))
        assert run["cases"] == detect(run["frames"])


def test_reviews_are_separate(tmp_path):
    assert reviews(b"a", (0, "Flagged"), tmp_path) == {0: "Flagged"}
    assert reviews(b"b", directory=tmp_path) == {}
    assert reviews(b"a", (0, "Pending"), tmp_path) == {0: "Pending"}
    with pytest.raises(ValueError):
        run_path("../outside")


def test_decisions_in_app(tmp_path, monkeypatch):
    import traffic_vision.violations as v

    testing = pytest.importorskip("streamlit.testing.v1")
    cases = json.loads(gzip.decompress(run_path("bologna").read_bytes()))["cases"]
    store = v.reviews
    monkeypatch.setattr(
        v, "reviews", lambda data, decision=None: store(data, decision, tmp_path)
    )
    a = testing.AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "pages/4_Reviews.py")
    ).run(timeout=30)
    assert not a.exception
    assert int(a.metric[0].value) == len(cases)
    next(b for b in a.button if b.label == "Dismiss").click().run(timeout=30)
    assert not a.exception
    assert int(a.metric[0].value) == len(cases) - 1
    a.radio[0].set_value("Dismissed").run(timeout=30)
    next(b for b in a.button if b.label == "Reopen").click().run(timeout=30)
    assert int(a.metric[0].value) == len(cases)


def test_two_violation_models_reproduce_mixed_replay():
    torch = pytest.importorskip("torch")
    from traffic_vision.violation_ml import classify, MODEL

    model = json.loads(MODEL.read_text())
    split = model["split"]
    assert not set(split["test"]).intersection(split["train"] + split["validation"])
    data = json.loads(gzip.decompress(run_path("violations").read_bytes()))
    assert data["cases"] == classify(data["frames"], model)
    speeding = {c["id"] for c in data["cases"] if c["type"] == "speeding"}
    red = {c["id"] for c in data["cases"] if c["type"] == "red_light"}
    assert len(red) > 1 and speeding & red
    for case in data["cases"]:
        assert 0 <= case["score"] <= 1
        assert case["status"] == "review_required"
        if case["type"] == "red_light":
            assert case["past_line"] >= 0 and case["before_line"] >= 0
            assert (
                3599
                + case["time"]
                + (45 if case["direction"] in ("East", "West") else 0)
            ) % 90 >= 45


def test_retrained_replays():
    pytest.importorskip("torch")
    from traffic_vision.violations import DEFAULT_RUN
    from traffic_vision.violation_ml import classify, MODEL

    model = json.loads(MODEL.with_name("stress_model.json").read_text())
    for key in (DEFAULT_RUN, "city_rush", "city_normal"):
        run = json.loads(gzip.decompress(run_path(key).read_bytes()))
        assert run["violation_ml"] == model["version"] == 2
        assert run["city_forecast"]
        assert run["cases"] == classify(run["frames"], model)
        points = [row for batch in run["readings"][11:] for row in batch]
        assert any(row["forecast"] != row["baseline"] for row in points)
        assert {row["mode"] for row in points} == {"Direct", "Smoothed"}
