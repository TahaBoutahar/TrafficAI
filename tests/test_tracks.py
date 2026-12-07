from types import SimpleNamespace

from traffic_vision.calibration import RoadCalibration
from traffic_vision.tracks import VehicleTrack


def settings(**overrides):
    values = dict(
        warmup_seconds=0.0,
        speed_window_seconds=1.0,
        stationary_seconds=2.0,
        moving_threshold_kmh=5.0,
        parked_threshold_kmh=1.5,
        trail_length=10,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_track_becomes_moving_from_metric_motion():
    calibration = RoadCalibration(pixels_per_meter=10)
    track = VehicleTrack(1, "car", 0, 0.0, 0, 0.0)
    track.update(0, 0.0, (0, 0), calibration, settings())
    speed = track.update(10, 1.0, (20, 0), calibration, settings())
    assert speed > 5
    assert track.state == "moving"
    assert track.distance_m == 2


def test_stationary_track_requires_dwell_before_parked():
    calibration = RoadCalibration(pixels_per_meter=10)
    track = VehicleTrack(2, "car", 0, 0.0, 0, 0.0)
    for second in range(4):
        track.update(second, float(second), (0, 0), calibration, settings())
    assert track.state == "parked"
