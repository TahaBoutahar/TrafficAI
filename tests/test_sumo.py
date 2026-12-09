import shutil

import pandas as pd
import pytest

from traffic_vision.sumo import SumoScenario, run_sumo


def test_sumo_scenario_exports_five_minute_sensor_data(tmp_path):
    if not shutil.which("sumo") or not shutil.which("netconvert"):
        pytest.skip("Eclipse SUMO is not installed")
    scenario = SumoScenario(duration_minutes=60, normal_vph=600, rush_vph=1800,
                            rush_start_minutes=10, rush_duration_minutes=30)
    measures, speeds = run_sumo(scenario, tmp_path)
    assert speeds.shape == (12, 3)
    assert speeds.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=5)).all()
    approach = measures[measures.edge == "approach"]
    assert approach.flow_veh_5min.gt(0).all()
    assert approach[approach.minute.between(15, 40)].speed_mph.mean() < \
        approach[approach.minute.between(5, 10)].speed_mph.mean()
    assert (tmp_path / "demo.sumocfg").is_file()
    assert (tmp_path / "scenario.json").is_file()
