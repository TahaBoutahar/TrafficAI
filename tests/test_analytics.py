from traffic_vision.analytics import inside_roi, update_line_crossings
from traffic_vision.tracks import VehicleTrack


def test_roi_filter():
    roi = [[0, 0], [100, 0], [100, 100], [0, 100]]
    assert inside_roi((50, 50), roi)
    assert not inside_roi((150, 50), roi)


def test_line_crossing_is_recorded_once_per_side_change():
    track = VehicleTrack(1, "car", 0, 0, 0, 0)
    lines = [{"name": "gate", "points": [[0, 50], [100, 50]]}]
    assert update_line_crossings(track, (10, 40), lines, 0) == []
    events = update_line_crossings(track, (10, 60), lines, 1)
    assert len(events) == 1
    assert events[0]["line"] == "gate"
