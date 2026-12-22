"""Nine connected SUMO junctions. All observations come from simulated traffic."""

from pathlib import Path
import random
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

DIRECTIONS = "NSEW"
ROADS = [f"J{i}{d}" for i in range(9) for d in DIRECTIONS]


def write(root, file):
    ET.ElementTree(root).write(file, encoding="utf-8")


def network(folder, spacing=240, limit=50, signals=None):
    nodes, edges, links = [ET.Element(x) for x in ("nodes", "edges", "connections")]
    for i in range(9):
        ET.SubElement(
            nodes,
            "node",
            id=f"J{i}",
            x=str(i % 3 * spacing),
            y=str(-(i // 3) * spacing),
            type="traffic_light",
        )
    routes = {}
    for n in range(3):
        for d, opposite in zip(DIRECTIONS, "SNWE"):
            line = [n + 3 * j if d in "NS" else 3 * n + j for j in range(3)]
            if d in "SE":
                line.reverse()
            start = f"{d}{n}"
            x, y = {
                "N": (n * spacing, spacing),
                "S": (n * spacing, -3 * spacing),
                "E": (3 * spacing, -spacing * n),
                "W": (-spacing, -spacing * n),
            }[d]
            ET.SubElement(nodes, "node", id=start, x=str(x), y=str(y))
            ids = [start] + [f"J{i}" for i in line] + [f"{opposite}{n}"]
            route = [f"J{i}{d}" for i in line] + [start + "out"]
            routes[start] = route
            for key, a, b in zip(route, ids, ids[1:]):
                ET.SubElement(
                    edges,
                    "edge",
                    id=key,
                    **{"from": a, "to": b},
                    numLanes="1",
                    speed=str(round(limit / 3.6, 2)),
                )
            for a, b in zip(route, route[1:]):
                ET.SubElement(links, "connection", **{"from": a, "to": b})
    for name, root in zip(("nodes", "edges", "links"), (nodes, edges, links)):
        write(root, folder / (name + ".xml"))
    subprocess.run(
        [
            "netconvert",
            "-n",
            "nodes.xml",
            "-e",
            "edges.xml",
            "-x",
            "links.xml",
            "-o",
            "city.net.xml",
        ],
        cwd=folder,
        check=True,
        capture_output=True,
    )
    if signals:
        path = folder / "city.net.xml"
        tree = ET.parse(path)
        for signal in tree.iter("tlLogic"):
            ns, ew, offset = signals[signal.get("id")]
            signal.set("offset", str(offset))
            for phase, duration in zip(
                signal.findall("phase"), (ns, 3, ew, 3), strict=True
            ):
                phase.set("duration", str(duration))
        tree.write(path)
    return routes


def simulate(
    folder,
    seed,
    volume=100,
    duration=120,
    fast=5,
    training=False,
    record=False,
    red=0,
    violation_training=False,
    spacing=240,
    limit=50,
    signals=None,
    forecast_seconds=None,
):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    routes = network(folder, spacing, limit, signals)
    rng = random.Random(seed)
    end = forecast_seconds or (
        900 if violation_training else (1800 if training else 5400)
    )
    root = ET.Element("routes")
    ET.SubElement(
        root, "vType", id="fast", speedFactor="1.45", speedDev="0", maxSpeed="23"
    )
    if red:
        for name, factor in (("late", "1.0"), ("both", "1.45")):
            ET.SubElement(
                root,
                "vType",
                id=name,
                speedFactor=factor,
                speedDev="0",
                jmDriveAfterRedTime="12",
                jmDriveAfterRedSpeed="16.7",
                jmDriveAfterYellowTime="3",
            )
    if signals:
        for vehicle in root.findall("vType"):
            vehicle.set("speedDev", "0.12")
            vehicle.set("maxSpeed", "32")
            if vehicle.get("id") in ("fast", "both"):
                vehicle.set("speedFactor", str(rng.uniform(1.1, 1.45)))
    for k, path in routes.items():
        ET.SubElement(root, "route", id=k, edges=" ".join(path))
    schedule = []
    if forecast_seconds:
        demand = [rng.choice([0.45, 0.8, 1.1, 1.55]) for _ in range((end + 899) // 900)]
    for t in range(0, end, 180):
        for k in routes:
            rate = rng.randint(320, 660)
            if training or t >= 3420:
                rate *= rng.choice([0.65, 1.0, 1.25, 1.8]) * volume / 100
            if forecast_seconds:
                rate *= demand[t // 900]
            # Include some vehicles with both behaviours. Labels come from actual motion.
            late = (
                red / 100 if violation_training or forecast_seconds or t >= 3420 else 0
            )
            quick = fast / 100
            mixed = min(quick, late) * 0.5
            for kind, fraction in [
                ("car", 1 - quick - late + mixed),
                ("fast", quick - mixed),
                ("late", late - mixed),
                ("both", mixed),
            ]:
                if fraction == 0:
                    continue
                flow = ET.Element(
                    "flow",
                    id=f"{k}-{t}-{kind}",
                    route=k,
                    departSpeed="max",
                    begin=str(t),
                    end=str(t + 180),
                    probability=str(rate * fraction / 3600),
                )
                if kind != "car":
                    flow.set("type", kind)
                schedule.append((t, flow))
    if duration:
        times = (
            range(60, end - 100, 150 if forecast_seconds else 48)
            if training
            else (
                3500,
                3690,
                3870,
                4030,
                4090,
                4280,
                4510,
                4630,
                4700,
                4890,
                5020,
                5110,
            )
        )
        for j, t in enumerate(times):
            k = rng.choice(list(routes))
            road = rng.choice(routes[k][:3])
            if not training and j == 0:
                k, road = "N1", "J4N"
            v = ET.Element(
                "vehicle", id=f"incident{j}", route=k, depart=str(t), departSpeed="max"
            )
            ET.SubElement(
                v,
                "stop",
                lane=road + "_0",
                endPos=str(rng.randint(130, 198)),
                duration=str(
                    rng.choice([60, 90, 120, 180, 240]) if training else duration
                ),
            )
            schedule.append((t, v))
    for _, element in sorted(schedule, key=lambda item: item[0]):
        root.append(element)
    write(root, folder / "routes.xml")
    sensors = ET.Element("additional")
    ET.SubElement(
        sensors,
        "edgeData",
        id="traffic",
        period="30",
        file="traffic.xml",
        edges=" ".join(ROADS),
    )
    if signals and not forecast_seconds:
        ET.SubElement(sensors, "timedEvent", type="SaveTLSStates", dest="tls.xml")
    write(sensors, folder / "sensors.xml")
    cmd = [
        "sumo",
        "-n",
        "city.net.xml",
        "-r",
        "routes.xml",
        "-a",
        "sensors.xml",
        "--seed",
        str(seed),
        "--no-step-log",
        "--time-to-teleport",
        "-1",
        "--end",
        str(end),
        "--stop-output",
        "stops.xml",
        "--stop-output.write-unfinished",
    ]
    if record:
        cmd += [
            "--fcd-output",
            "cars.xml",
            "--device.fcd.begin",
            "0" if violation_training else "3599",
            "--device.fcd.period",
            "1" if red or violation_training else "2",
            "--fcd-output.attributes",
            "id,x,y,speed,angle,lane",
        ]
    subprocess.run(cmd, cwd=folder, check=True, capture_output=True)
    return observations(folder, end)


def observations(folder, end):
    values = np.zeros((end // 30, 36, 5), dtype=np.float32)
    for t, interval in enumerate(
        ET.parse(folder / "traffic.xml").getroot().findall("interval")
    ):
        for road in interval:

            def value(key):
                return float(road.get(key, "0"))

            values[t, ROADS.index(road.get("id"))] = [
                value("speed") / 14,
                value("density") / 100,
                value("waitingTime") / 600,
                value("left") / 20,
                (value("entered") + value("departed")) / 20,
            ]
    labels = np.zeros(values.shape[:2], dtype=np.float32)
    blocks = []
    for item in ET.parse(folder / "stops.xml").getroot().findall("stopinfo"):
        road = ROADS.index(item.get("lane").split("_")[0])
        start = int(float(item.get("started")))
        finish = int(float(item.get("ended", end)))
        if start < 0:
            continue
        if finish < 0:
            finish = end
        times = np.arange(1, len(values) + 1) * 30 - 1
        labels[(times >= start) & (times < finish), road] = 1
        blocks.append(
            dict(
                road=road, start=start - 3599, end=finish - 3599, vehicle=item.get("id")
            )
        )
    return values, labels, blocks
