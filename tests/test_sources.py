from traffic_vision.sources import resolve_video_source


def test_webcam_index_is_live():
    source = resolve_video_source("0")
    assert source.capture_value == 0
    assert source.is_live
    assert source.public_name == "webcam:0"


def test_network_camera_credentials_are_redacted():
    source = resolve_video_source("rtsp://admin:secret@192.0.2.10:554/live?token=private")
    assert source.capture_value.startswith("rtsp://admin:secret@")
    assert source.public_name == "rtsp://192.0.2.10:554/live"
    assert "secret" not in source.public_name
    assert "private" not in source.public_name


def test_video_file_is_not_live(tmp_path):
    path = tmp_path / "camera.mp4"
    path.touch()
    source = resolve_video_source(path)
    assert not source.is_live
    assert source.stem == "camera"
