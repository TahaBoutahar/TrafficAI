"""Prepare ninety minutes of traffic per network for the main dashboard."""

from pathlib import Path
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import subprocess
import xml.etree.ElementTree as ET

RESCO = Path("tmp/city-input/sumo_rl/nets/RESCO")

ROOT = Path("outputs/city_networks")
NETWORKS = {"bologna": None, "cologne": "cologne8", "ingolstadt": "ingolstadt21"}


def generate(city):
    folder = (ROOT / city).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    source = NETWORKS[city]
    extra = []
    if source:
        src = RESCO / source
        net = src / (source + ".net.xml")
        begin = int(
            ET.parse(src / (source + ".sumocfg")).find("time/begin").get("value")
        )
        streams = [(src / (source + ".rou.xml"), 3600)]
    else:
        src = Path("tmp/bologna-preview")
        net = src / "network.xml"
        begin = 0
        streams = [
            (src / "preview.rou.xml", 340),
            (src / "joined_busses.rou.xml", 3600),
        ]
        extra = [
            src / ("joined_" + name + ".add.xml")
            for name in ("bus_stops", "vtypes", "tls")
        ]
    (folder / "network.xml").write_bytes(net.read_bytes())
    routes = ET.Element("routes")
    departures = []
    for path, period in streams:
        for item in ET.parse(path).getroot():
            if item.tag == "vType":
                routes.append(item)
                continue
            for offset in range(0, 5400, period):
                depart = float(item.get("depart")) - begin + offset
                if not 0 <= depart < 5400:
                    continue
                v = deepcopy(item)
                v.set("id", item.get("id") + "_" + str(offset))
                v.set("depart", str(depart))
                departures.append((depart, v))
    for _, v in sorted(departures, key=lambda p: p[0]):
        routes.append(v)
    ET.ElementTree(routes).write(folder / "trips.xml")
    (folder / "record.xml").write_text(
        '<additional><edgeData id="roads" period="30" excludeEmpty="true" file="edges.xml"/><timedEvent type="SaveTLSStates" dest="tls.xml"/></additional>'
    )
    cmd = [
        "sumo",
        "-n",
        "network.xml",
        "-r",
        "trips.xml",
        "-a",
        ",".join([str(p.resolve()) for p in extra] + ["record.xml"]),
        "--seed",
        "42",
        "--end",
        "5400",
        "--device.fcd.begin",
        "3599",
        "--fcd-output",
        "cars.xml",
        "--no-step-log",
        "--no-warnings",
    ]
    subprocess.run(cmd, cwd=folder, check=True)
    print(city, "ready", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(generate, NETWORKS))
