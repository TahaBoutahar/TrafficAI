from traffic_vision.feedback import deterministic_feedback, measured_summary


def test_uncalibrated_feedback_does_not_present_speed_as_enforcement_ready():
    report = {
        "frames": 100,
        "vehicles": 2,
        "classes": {"car": 2},
        "states": {"moving": 2},
        "line_crossings": 0,
        "ticket_candidates": 0,
        "ticket_types": {},
        "metric_calibration": False,
    }
    summary = measured_summary(report, [{"max_speed_kmh": 80}], [])
    feedback = deterministic_feedback(summary)
    assert "not metrically calibrated" in feedback
    assert "must not be used for enforcement" in feedback
