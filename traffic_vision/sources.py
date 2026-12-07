from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


LIVE_SCHEMES = {"rtsp", "rtsps", "http", "https", "rtmp"}


@dataclass(frozen=True)
class VideoSource:
    capture_value: int | str
    public_name: str
    stem: str
    is_live: bool


def resolve_video_source(source: str | Path | int) -> VideoSource:
    """Normalize files, webcam indexes and network streams for OpenCV."""
    if isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
        index = int(source)
        return VideoSource(index, f"webcam:{index}", f"webcam_{index}", True)

    raw = str(source).strip()
    parsed = urlsplit(raw)
    if parsed.scheme.lower() in LIVE_SCHEMES:
        # Never leak RTSP/HTTP credentials into reports or filenames.
        host = parsed.hostname or "network_camera"
        public_netloc = host + (f":{parsed.port}" if parsed.port else "")
        public = urlunsplit((parsed.scheme, public_netloc, parsed.path, "", ""))
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{parsed.scheme}_{host}").strip("_")
        return VideoSource(raw, public, stem or "network_camera", True)

    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Video does not exist: {path}")
    return VideoSource(str(path), str(path.resolve()), path.stem, False)
