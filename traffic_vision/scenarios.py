"""Controlled stress events for the existing SUMO junction."""

import xml.etree.ElementTree as ET

from .config import TicketConfig
from .tickets import TicketDetector
from .tracks import VehicleTrack

# Vehicles per hour from north, south, east and west.
WAVES = [
    (3300, (1000, 950, 660, 610)),
    (3650, (1450, 1150, 600, 650)),
    (3890, (450, 400, 1350, 1150)),
    (4280, (1260, 900, 950, 800)),
    (4600, (350, 450, 550, 380)),
    (4810, (1250, 1100, 1500, 1190)),
    (5150, (360, 370, 440, 320)),
]


def stress_routes(path, volume=100, duration=120, fast=5):
    root = ET.parse(path).getroot()
    for flow in root.findall("flow"):
        if int(flow.get("begin")) >= 3300:
            root.remove(flow)
        elif int(flow.get("end")) > 3300:
            flow.set("end", "3300")
    root.insert(
        0,
        ET.Element("vType", id="fast", speedFactor="1.45", speedDev="0", maxSpeed="23"),
    )
    scheduled = []
    for i, (start, rates) in enumerate(WAVES):
        end = WAVES[i + 1][0] if i + 1 < len(WAVES) else 5400
        for d, rate in zip("NSEW", rates):
            for kind, fraction in [("normal", 1 - fast / 100), ("fast", fast / 100)]:
                if fraction == 0:
                    continue
                flow = ET.Element(
                    "flow",
                    id=f"{kind}-{i}-{d}",
                    route=d,
                    begin=str(start),
                    end=str(end),
                    probability=str(rate * volume / 100 * fraction / 3600),
                    departSpeed="max",
                )
                if kind == "fast":
                    flow.set("type", "fast")
                scheduled.append((start, flow))
    for depart, d in [(3570, "E"), (4430, "S"), (4900, "W")]:
        if not duration:
            continue
        v = ET.Element(
            "vehicle",
            id="breakdown-" + d,
            route=d,
            depart=str(depart),
            departSpeed="max",
        )
        ET.SubElement(v, "stop", lane=d + "in_0", endPos="352", duration=str(duration))
        scheduled.append((depart, v))
    for _, element in sorted(scheduled, key=lambda x: x[0]):
        root.append(element)
    ET.ElementTree(root).write(path, encoding="utf-8")


def speeding_cases(frames, interval=1):
    """Use SUMO ground truth, never camera confidence or pixel calibration."""
    detector = TicketDetector(
        TicketConfig(
            speed_limit_kmh=50, speed_tolerance_kmh=5, speed_min_duration_seconds=2
        ),
        True,
    )
    events = []
    previous = set()
    for t, (_, cars) in enumerate(frames):
        current = set()
        for i, x, y, speed, angle in cars:
            current.add(i)
            if i not in previous:
                detector.speeding_since.pop(i, None)
            track = VehicleTrack(i, "car", 0, 0.0, 0, 0.0)
            track.current_speed_kmh = speed * 3.6
            for event in detector.evaluate(
                track, [], t * interval, t, 1.0, [0, 0, 0, 0]
            ):
                events.append(
                    dict(
                        time=t * interval,
                        id=i,
                        kmh=event["measured_speed_kmh"],
                        limit=event["limit_kmh"],
                        status=event["status"],
                    )
                )
        previous = current
    return events
