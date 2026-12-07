from traffic_vision.config import load_config


def test_newer_config_options_do_not_crash_older_loader(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "tickets:\n"
        "  enabled: true\n"
        "  allow_uncalibrated_speed_review: false\n"
        "  option_from_future_version: true\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.tickets.enabled is True
    assert config.tickets.allow_uncalibrated_speed_review is False
