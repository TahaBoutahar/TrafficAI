"""Portable synchronized playback of SUMO's fixed and DQN vehicle traces."""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


def frames(path):
    result = []
    for _, node in ET.iterparse(path):
        if node.tag == "timestep":
            result.append(
                [[round(float(v.get(k)), 1) for k in ("x", "y", "speed")] for v in node]
            )
            node.clear()
    return result


def export(run):
    events = [
        json.loads(line)
        for line in (run / "transitions.jsonl").read_text().splitlines()
    ]
    data = []
    for policy in ("fixed", "dqn"):
        rows = [r for r in events if r.get("policy") == policy and r["seed"] == 1001]
        positions = frames(run / (policy + ".xml"))
        if len(positions) != 1800 or rows[-1]["time"] != 1800:
            raise ValueError("Incomplete comparison")
        data.append(
            [positions, [[r["action"], round(-140 * r["reward"])] for r in rows]]
        )
    html = Path(__file__).with_name("replay.html").read_text()
    (run / "comparison.html").write_text(
        html.replace("/*TRACE*/", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]))
