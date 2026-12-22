import numpy as np
import pytest
from traffic_vision.supervisor import SpeedHistory, candidates


def test_analyst_feeds_predictor():
    torch = pytest.importorskip("torch")
    from traffic_vision.traffic_analyst import Analyst

    analyst = Analyst()
    policy = lambda state: torch.tensor([0.0, 1.0])
    predictor = lambda x: x[:, -1, :].repeat(1, 3)
    for _ in range(11):
        assert analyst.analyze(20, policy, predictor)["forecast"] is None
    row = analyst.analyze(10, policy, predictor)
    assert row["mode"] == "Smoothed"
    assert row["change"] == -10
    assert row["selected"] == 15
    assert row["forecast"] == [15] * 3
    assert row["baseline"] == [10] * 3
    assert analyst.analyze(8, None, None)["selected"] == 8


def test_passive_reset(tmp_path):
    from unittest.mock import Mock
    from traffic_vision.sumo_control import Junction

    env = Junction.__new__(Junction)
    env.output = tmp_path
    env.gui = False
    env.connection = Mock()
    env.observe = Mock()
    env.reset(42, passive=True)
    env.connection.trafficlight.setRedYellowGreenState.assert_not_called()


def test_review(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text(
        "ticket_id,type,status\na,speed,review_required\nb,speed,dismissed\n"
    )
    assert [c["ticket_id"] for c in candidates(path)] == ["a"]


def test_history():
    from unittest.mock import Mock

    c = Mock()
    h = SpeedHistory()
    c.simulation.getTime.return_value = 300
    c.edge.getLastStepVehicleNumber.return_value = 2
    c.edge.getLastStepMeanSpeed.return_value = 10
    for _ in range(13):
        h.sample(c)
    assert len(h.history) == 12
    np.testing.assert_allclose(h.history[-1], 22.36936)
    c.edge.getLastStepVehicleNumber.return_value = 0
    h.sample(c)
    assert not h.history


def test_analyst_forecast_time_alignment():
    torch = pytest.importorskip("torch")
    import pandas as pd
    from scripts.evaluate_analyst import compare

    data = pd.DataFrame({d: np.arange(30) for d in "NSEW"})
    data["minute"] = (data.N + 1) * 5
    data["seed"] = 1
    result = compare(
        data,
        lambda x: x[:, -1, :].repeat(1, 3),
        {"direct": lambda s: torch.tensor([1.0, 0.0])},
    )
    assert result.groupby("horizon").size().to_dict() == {15: 64, 30: 52, 60: 28}
    np.testing.assert_allclose(result.direct, result.lstm)
    np.testing.assert_allclose(result.observed, result.direct + result.horizon / 5)
