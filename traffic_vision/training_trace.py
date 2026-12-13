"""Durable, uniquely named experiment records for reproducible handover."""

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def start_run(root, parameters, inputs=()):
    output = Path(root) / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    )
    output.mkdir(parents=True)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True
    )
    manifest = dict(
        parameters=parameters,
        seed=42,
        python=platform.python_version(),
        git_revision=revision.stdout.strip(),
        uncommitted_changes=bool(dirty.stdout.strip()),
        input_sha256={
            str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in inputs
        },
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Experiment trace: {output.resolve()}", flush=True)
    return output


def write_event(stream, **event):
    stream.write(json.dumps(event) + "\n")
    stream.flush()
