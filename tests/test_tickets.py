from types import SimpleNamespace

from traffic_vision.tickets import TicketDetector
from traffic_vision.tracks import VehicleTrack


def ticket_config(**overrides):
    values = dict(
        enabled=True,
        speed_limit_kmh=50.0,
        speed_tolerance_kmh=5.0,
        speed_min_duration_seconds=0.5,
        allow_uncalibrated_speed_review=True,
        parking_grace_seconds=20.0,
        review_all_parked=False,
        no_parking_zones=[],
        violation_lines=[],
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def track(track_id=1):
    return VehicleTrack(track_id, "car", 0, 0.0, 0, 0.0)


def test_speeding_requires_metric_calibration_and_duration():
    vehicle = track()
    vehicle.current_speed_kmh = 70.0
    box = [0, 0, 100, 100]
    detector = TicketDetector(ticket_config(), metric_calibration=True)
    assert detector.evaluate(vehicle, [], 0.0, 1, .9, box) == []
    events = detector.evaluate(vehicle, [], 0.6, 2, .9, box)
    assert events[0]["type"] == "speeding"
    assert detector.evaluate(vehicle, [], 1.0, 3, .9, box) == []

    unsafe_scale = TicketDetector(
        ticket_config(allow_uncalibrated_speed_review=False), metric_calibration=False
    )
    assert unsafe_scale.evaluate(vehicle, [], 1.0, 3, .9, box) == []


def test_uncalibrated_speed_can_only_create_calibration_candidate():
    vehicle = track(3)
    vehicle.current_speed_kmh = 70.0
    detector = TicketDetector(ticket_config(), metric_calibration=False)
    detector.evaluate(vehicle, [], 0.0, 1, .9, [0, 0, 10, 10])
    event = detector.evaluate(vehicle, [], 0.6, 2, .9, [0, 0, 10, 10])[0]
    assert event["type"] == "possible_speeding"
    assert event["status"] == "calibration_required"


def test_wrong_way_crossing_creates_review_candidate():
    vehicle = track(2)
    detector = TicketDetector(
        ticket_config(
            speed_limit_kmh=None,
            violation_lines=[{"name": "exit", "allowed_direction": "A_to_B", "type": "wrong_way"}],
        ),
        metric_calibration=False,
    )
    events = detector.evaluate(
        vehicle, [{"line": "exit", "direction": "B_to_A", "time_s": 2.0}],
        2.0, 50, .8, [1, 2, 3, 4],
    )
    assert events[0]["status"] == "review_required"
    assert events[0]["observed_direction"] == "B_to_A"
