"""External check on same-lane speeds and identifiable signal crossings in Bologna."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import torch
from scripts.stress_data import ROOT
from scripts.train_stress import predict, evaluate
from traffic_vision.violation_ml import network, MODEL, KINDS


def check(folder):
    net = ET.parse(folder / "network.xml")
    lanes = {
        e.get("id"): (float(e.get("speed")), float(e.get("length")))
        for e in net.iter("lane")
    }
    links = {}
    for e in net.iter("connection"):
        if e.get("tl") and e.get("via"):
            src = e.get("from") + "_" + e.get("fromLane")
            links[src, e.get("via")] = (e.get("tl"), int(e.get("linkIndex")))
    states = {}
    for e in ET.parse(folder / "tls.xml").iter("tlsState"):
        t = int(float(e.get("time")))
        for idx, color in enumerate(e.get("state")):
            states[e.get("id"), idx, t] = color == "r"
    rows = {k: [] for k in KINDS}
    a = b = {}
    for _, step in ET.iterparse(folder / "cars.xml"):
        if step.tag != "timestep":
            continue
        t = int(float(step.get("time")))
        c = {
            v.get("id"): (v.get("lane"), float(v.get("speed")), float(v.get("pos")))
            for v in step
        }
        step.clear()
        if t >= 147 and t % 2:
            for key, new in c.items():
                if key not in a or key not in b:
                    continue
                old, mid = a[key], b[key]
                lane, u, pos = old
                v = new[1]
                limit, length = lanes[lane]
                if (
                    lane == mid[0] == new[0]
                    and not lane.startswith(":")
                    and max(u, v) > limit - 5 / 3.6
                ):
                    move = new[2] - pos
                    shift = limit - 50 / 3.6
                    rows["speeding"].append(
                        [
                            (u - shift - 15) / 5,
                            (v - shift - 15) / 5,
                            (move - 2 * shift - 30) / 10,
                            (v - u) / 5,
                            (move - u - v) / 5,
                            float(min(u, v, mid[1]) > limit + 5 / 3.6),
                        ]
                    )
                for start, end, second in [(old, mid, t - 1), (mid, new, t)]:
                    link = links.get((start[0], end[0]))
                    if not link or start[0] != lane:
                        continue
                    signal, index = link
                    rows["red_light"].append(states[signal, index, second])
        a, b = b, c
    report = {
        "red_light": {
            "crossings": len(rows["red_light"]),
            "positives": sum(rows["red_light"]),
        }
    }
    for k in ["speeding"]:
        values = torch.tensor(rows[k])
        report[k] = {}
        for name, path in [("original", MODEL), ("retrained", ROOT / "model.json")]:
            m = json.loads(path.read_text())[k]
            model = network()
            model.load_state_dict(
                {key: torch.tensor(v) for key, v in m["weights"].items()}
            )
            report[k][name] = evaluate(
                predict(model, values[:, :5]), values[:, 5], 0, m["threshold"]
            )
    print(report)
    (ROOT / "bologna.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in [
            "network.xml",
            "preview.rou.xml",
            "joined_busses.rou.xml",
            "joined_bus_stops.add.xml",
            "joined_vtypes.add.xml",
            "joined_tls.add.xml",
        ]:
            shutil.copy(Path("tmp/bologna-preview") / name, folder)
        (folder / "log.xml").write_text(
            '<additional><timedEvent type="SaveTLSStates" dest="tls.xml"/></additional>'
        )
        subprocess.run(
            [
                "sumo",
                "-n",
                "network.xml",
                "-r",
                "preview.rou.xml,joined_busses.rou.xml",
                "-a",
                "joined_bus_stops.add.xml,joined_vtypes.add.xml,joined_tls.add.xml,log.xml",
                "--end",
                "265",
                "--fcd-output",
                "cars.xml",
                "--device.fcd.begin",
                "145",
                "--seed",
                "42",
                "--no-step-log",
            ],
            cwd=folder,
            check=True,
        )
        check(folder)
