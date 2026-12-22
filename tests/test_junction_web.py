import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_embedded_junction_matches_playback_window():
    run = json.loads((ROOT / "traffic_vision/web/replay.json").read_text())
    assert len(run["frames"]) == 1801
    assert len(run["readings"]) == 18
    for lights, cars in run["frames"]:
        assert len(lights) == 2 and set(lights) <= set("Gyr")
        assert len({vehicle[0] for vehicle in cars}) == len(cars)
    for batch in run["readings"][11:]:
        assert len(batch) == 4
        for road in batch:
            assert len(road["forecast"]) == 3
            assert road["mode"] in ("Direct", "Smoothed")


def test_home_and_review_pages():
    import pytest

    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(ROOT / "forecast_dashboard.py")).run(timeout=30)
    assert not app.exception
    for name in ["Bologna", "Cologne", "Ingolstadt"]:
        next(b for b in app.button if b.label == name).click().run(timeout=30)
        assert not app.exception
    assert not any("grid" in b.label.lower() for b in app.button)
    app.switch_page("pages/4_Reviews.py").run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "Ticket review"


def test_city_replays():
    import gzip

    for preset in ("normal", "rush"):
        data = json.loads(
            gzip.decompress((ROOT / f"traffic_vision/web/{preset}.gz").read_bytes())
        )
        assert len(data["frames"]) == 901
        assert len(data["risk"]) == len(data["truth"]) == 61
        assert all(len(roads) == 36 for roads in data["risk"])
        assert all(len(readings) == 36 for readings in data["readings"])
        assert bool(data["blocks"]) == (preset == "rush")
        for block in data["blocks"]:
            assert 0 <= block["road"] < 36
        for event in data["cases"]:
            assert event["kmh"] > 55 and event["status"] == "review_required"


def test_network_models_and_replay_alignment():
    import gzip
    from traffic_vision.violations import run_path

    for city, count in [("bologna", 28), ("cologne", 7), ("ingolstadt", 24)]:
        data = json.loads(gzip.decompress(run_path(city).read_bytes()))
        assert data["roads"] and len(data["signals"]) == count
        assert len(data["frames"]) == 901
        assert len(data["risk"]) == 61
        assert len(data["readings"]) == 18
        assert all(len(batch) == count for batch in data["risk"] + data["readings"])
        assert data["city_forecast"] and data["violation_ml"] == 3
        report = data["evaluation"]
        assert report["city"] == city
        seeds = sum(report["split"].values(), [])
        assert len(set(seeds)) == len(seeds) == 8
        assert data["seed"] in report["split"]["demo"]
        summary = json.loads(
            (ROOT / "traffic_vision/web/city_scores.json").read_text()
        )[city]
        for key in ["dl", "drl", "old_pair", "old_policy", "old_dl"]:
            assert summary[key] == report["forecast"]["overall"][key]
        for key in ["red_light", "speeding"]:
            m = report["violations"][key]["test"]
            assert (
                summary[key]
                == m["f1"]
                == 2 * m["hits"] / (2 * m["hits"] + m["false_alerts"] + m["misses"])
            )
        red = [c for c in data["cases"] if c["type"] == "red_light"]
        assert red and all(c["signal_red"] for c in red)
        assert all(
            len(r["forecast"]) == len(r["baseline"]) == 3
            for batch in data["readings"][11:]
            for r in batch
        )
        for case in data["cases"]:
            assert 1 <= case["junction"] <= count
            assert any(v[0] == case["id"] for v in data["frames"][case["time"] // 2][1])


def test_extended_analyst_scores():
    from statistics import mean
    import pytest

    web = ROOT / "traffic_vision/web"
    extension = json.loads((web / "analyst_extension.json").read_text())
    current = json.loads((web / "city_scores.json").read_text())
    assert set(extension) == set(current)
    for city, tests in extension.items():
        for split, seeds in [("fresh", range(701, 707)), ("original", [301, 302])]:
            result = tests[split]
            runs = result["runs"]
            assert [r["seed"] for r in runs] == list(seeds)
            assert ("expanded" in result["scores"]) == (city == "cologne")
            for key, score in result["scores"].items():
                errors = [mean(r["errors"][key]) for r in runs]
                assert score["mae"] == pytest.approx(mean(errors))
                for base, field in [("dl", "wins"), ("tuned", "beat_current")]:
                    assert score[field] == sum(
                        r["means"][key] < r["means"][base] for r in runs
                    )
        for name, baseline in [("dl", "dl"), ("tuned", "drl")]:
            assert tests["original"]["scores"][name]["mae"] == pytest.approx(
                current[city][baseline], abs=1e-5
            )


def test_context_analyst_has_no_future_input():
    import pytest

    torch = pytest.importorskip("torch")
    from traffic_vision.context_analyst import observations, targets, ContextQ, select
    from traffic_vision.learning import SpeedLSTM

    torch.manual_seed(45)
    x = torch.rand(2, 36, 9)
    x[:, :, 0] *= 25
    model = SpeedLSTM().eval()
    prior = torch.tensor([10.0, 20.0])
    state, choices = observations(model, x, prior)
    x[:, 25:] += 20
    revised, options = observations(model, x, prior)
    torch.testing.assert_close(state[:, :14], revised[:, :14])
    torch.testing.assert_close(choices[:, :14], options[:, :14])
    net = ContextQ(state.shape[-1])
    torch.testing.assert_close(
        select(net, state, choices)[0][:, :14], select(net, revised, options)[0][:, :14]
    )
    _, valid = targets(x[:, :, 0])
    assert valid[0].sum(0).tolist() == [22, 19, 13]


def test_context_dashboard_matches_runs():
    from statistics import mean
    import pytest

    data = json.loads((ROOT / "traffic_vision/web/context_results.json").read_text())
    for city, n in [("bologna", 28), ("cologne", 7), ("ingolstadt", 24)]:
        report = data[city]
        assert len(report["replay"]) == 7
        for batch in report["replay"]:
            assert len(batch) == n
            for row in batch:
                assert len(row["strategies"]) == len(row["forecast"]) == 3
                assert (
                    min(row["forecast"]) >= 0
                    and row["queue"] >= 0
                    and row["density"] >= 0
                )
                assert row["green"] == -1 or 0 <= row["green"] <= 1
        runs = report["runs"]
        assert [r["seed"] for r in runs] == list(range(1001, 1007))
        assert report["wins"] == sum(
            r["averages"]["drl"] < r["averages"]["dl"] for r in runs
        )
        for r in runs:
            assert sum(r["counts"]) == sum(r["pairs"])
        for k in ("dl", "previous", "fixed", "drl"):
            assert report["overall"][k] == pytest.approx(
                mean(mean(r["horizons"][k]) for r in runs)
            )
