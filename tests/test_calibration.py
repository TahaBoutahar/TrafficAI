import pytest

from traffic_vision.calibration import RoadCalibration


def test_fallback_pixel_distance_is_converted_to_metres():
    calibration = RoadCalibration(pixels_per_meter=10)
    assert calibration.distance_m((0, 0), (30, 40)) == pytest.approx(5.0)
    assert not calibration.is_metric


def test_homography_maps_image_rectangle_to_metric_rectangle():
    calibration = RoadCalibration(
        [[0, 0], [100, 0], [100, 100], [0, 100]],
        [[0, 0], [10, 0], [10, 20], [0, 20]],
    )
    assert calibration.map_point((50, 50)) == pytest.approx((5, 10), abs=1e-4)
    assert calibration.is_metric


def test_bad_calibration_is_rejected():
    with pytest.raises(ValueError):
        RoadCalibration([[0, 0]], [[0, 0]])
