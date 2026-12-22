"""Generate independent SUMO splits using the city_networks route templates."""

from pathlib import Path
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
from scripts.city_networks import NETWORKS, ROOT as TEMPLATE

ROOT = Path("outputs/city_tuning")
SPLIT = {
    "train": [101, 102, 103, 104],
    "validation": [201],
    "test": [301, 302],
    "demo": [401],
}
END = 10800
START = END - 1801


def run(task, speeds_only=False, *, context_root=None):
    city, seed = task
    folder = ((context_root or ROOT) / city / str(seed)).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / ("speeds_complete" if speeds_only else "complete")
    if marker.exists():
        return
    src = TEMPLATE / city
    rng = random.Random(seed)
    tree = ET.parse(src / "trips.xml")
    routes = ET.Element("routes")
    for v in tree.findall("vType"):
        routes.append(v)
    for name, factor in [("late", "1.02"), ("latefast", "1.3"), ("quick", "1.32")]:
        a = ET.SubElement(routes, "vType", id=name, speedFactor=factor, speedDev="0.08")
        if name.startswith("late"):
            a.attrib.update(
                jmDriveAfterRedTime="12",
                jmDriveAfterRedSpeed="16.7",
                jmDriveAfterYellowTime="3",
            )
    demand = [rng.uniform(0.55, 1) for _ in range(18)]
    late = rng.uniform(0.18, 0.32)
    for offset in (0, 5400):
        for v in tree.getroot():
            if v.tag == "vType":
                continue
            t = offset + float(v.get("depart"))
            item = ET.Element(v.tag, dict(v.attrib))
            item.extend(v)
            item.set("id", str(offset) + "_" + v.get("id"))
            item.set("depart", str(t))
            if (
                v.get("type") != "ignoring"
                and "bus" not in v.get("type", "").lower()
                and v.find("stop") is None
            ):
                if rng.random() > demand[int(t // 600)]:
                    continue
                p = rng.random()
                if p < late:
                    item.set("type", "late" if p < late * 0.7 else "latefast")
                elif p < late + 0.07:
                    item.set("type", "quick")
            routes.append(item)
    ET.ElementTree(routes).write(folder / "routes.xml")
    (folder / "record.xml").write_bytes((src / "record.xml").read_bytes())
    if speeds_only:
        (folder / "record.xml").write_text(
            '<additional><edgeData id="roads" period="30" excludeEmpty="true" file="edges.xml"/></additional>'
        )
    extra = ["record.xml"]
    if city == "bologna":
        extra.extend(
            str(Path("tmp/bologna-preview", f"joined_{s}.add.xml").resolve())
            for s in ["bus_stops", "vtypes", "tls"]
        )
    cmd = [
        "sumo",
        "-n",
        str((src / "network.xml").resolve()),
        "-r",
        "routes.xml",
        "-a",
        ",".join(extra),
        "--seed",
        str(seed),
        "--end",
        str(END),
        *(
            []
            if speeds_only
            else ["--device.fcd.begin", str(START), "--fcd-output", "cars.xml"]
        ),
        "--no-step-log",
        "--no-warnings",
    ]
    if context_root is not None:
        cmd[cmd.index("--device.fcd.begin") : cmd.index("--no-step-log")] = [
            "--queue-output",
            "queues.xml",
            "--queue-output.period",
            "30",
        ]
    subprocess.run(cmd, cwd=folder, check=True)
    marker.touch()
    print(city, seed, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                run,
                [
                    (city, seed)
                    for group in SPLIT.values()
                    for seed in group
                    for city in NETWORKS
                ],
            )
        )
