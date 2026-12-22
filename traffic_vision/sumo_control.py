"""A four-way SUMO junction with two conflicting straight-through phases."""

import sys
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .sumo import ROOT, _write_xml


def traci_module():
    try:
        import traci
    except ImportError:
        sys.path.insert(0, str(ROOT / ".runtime/sumo-python"))
        import traci
    return traci


def build_junction(output, periods=2):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    nodes, edges, links, routes = (
        ET.Element(x) for x in ("nodes", "edges", "connections", "routes")
    )
    ET.SubElement(nodes, "node", id="center", x="0", y="0", type="traffic_light")
    for direction, x, y, opposite in [
        ("N", 0, 400, "S"),
        ("S", 0, -400, "N"),
        ("E", 400, 0, "W"),
        ("W", -400, 0, "E"),
    ]:
        ET.SubElement(nodes, "node", id=direction, x=str(x), y=str(y))
        ET.SubElement(
            edges,
            "edge",
            id=direction + "in",
            **{"from": direction, "to": "center"},
            numLanes="1",
            speed="13.89",
        )
        ET.SubElement(
            edges,
            "edge",
            id=direction + "out",
            **{"from": "center", "to": direction},
            numLanes="1",
            speed="13.89",
        )
        ET.SubElement(
            links, "connection", **{"from": direction + "in", "to": opposite + "out"}
        )
        ET.SubElement(
            routes, "route", id=direction, edges=direction + "in " + opposite + "out"
        )
    # Demand reverses halfway through each 30-minute episode.
    for phase in range(periods):
        for direction in "NSEW":
            demand = 650 if ((direction in "NS") == (phase % 2 == 0)) else 300
            ET.SubElement(
                routes,
                "flow",
                id=f"{direction}{phase}",
                route=direction,
                begin=str(phase * 900),
                end=str((phase + 1) * 900),
                probability=str(demand / 3600),
                departSpeed="max",
            )
    for filename, element in [
        ("nodes.xml", nodes),
        ("edges.xml", edges),
        ("connections.xml", links),
        ("routes.xml", routes),
    ]:
        _write_xml(element, output / filename)
    subprocess.run(
        [
            "netconvert",
            "-n",
            str(output / "nodes.xml"),
            "-e",
            str(output / "edges.xml"),
            "-x",
            str(output / "connections.xml"),
            "-o",
            str(output / "junction.net.xml"),
        ],
        check=True,
        capture_output=True,
    )
    return output


class Junction:
    def __init__(self, output, gui=False, periods=2):
        self.duration = periods * 900
        self.output = build_junction(output, periods)
        self.traci = traci_module()
        self.gui = gui
        self.connection = None

    def reset(self, seed, recording=None, *, passive=False):
        args = [
            "-n",
            str(self.output / "junction.net.xml"),
            "-r",
            str(self.output / "routes.xml"),
            "--seed",
            str(seed),
            "--no-step-log",
            "true",
            "--time-to-teleport",
            "-1",
        ]
        if recording:
            args += ["--fcd-output", str(self.output / recording)]
        if self.gui:
            args += [
                "--start",
                "--quit-on-end",
                "--delay",
                "3",
                "--window-size",
                "1100,760",
            ]
        if self.connection is None:
            self.traci.start(
                ["sumo-gui" if self.gui else "sumo", *args], label="learning"
            )
            self.connection = self.traci.getConnection("learning")
        else:
            self.connection.load(args)
        self.phase = 0
        if self.gui:
            view = self.connection.gui.getIDList()[0]
            x, y = self.connection.junction.getPosition("center")
            self.connection.gui.setBoundary(view, x - 145, y - 145, x + 145, y + 145)
        self.arrived = 0
        self.queue_seconds = 0
        if passive:
            return self.observe()
        controlled = self.connection.trafficlight.getControlledLinks("center")
        self.states = [
            "".join(
                "G" if (group[0][0][0] in "NS") == (phase == 0) else "r"
                for group in controlled
            )
            for phase in range(2)
        ]
        self.connection.trafficlight.setRedYellowGreenState("center", self.states[0])
        return self.observe()

    def observe(self):
        c = self.connection
        values = [c.edge.getLastStepHaltingNumber(d + "in") / 30 for d in "NSEW"]
        values += [c.edge.getLastStepVehicleNumber(d + "in") / 50 for d in "NSEW"]
        return np.array(values + [float(self.phase)], dtype=np.float32)

    def step(self, action, on_second=None):
        c = self.connection
        total = 0
        for second in range(min(14, self.duration - int(c.simulation.getTime()))):
            if action != self.phase and second == 0:
                c.trafficlight.setRedYellowGreenState(
                    "center", self.states[self.phase].replace("G", "y")
                )
            if action != self.phase and second == 3:
                c.trafficlight.setRedYellowGreenState(
                    "center", "r" * len(self.states[0])
                )
            if second == 4:
                c.trafficlight.setRedYellowGreenState("center", self.states[action])
            c.simulationStep()
            if on_second is not None:
                on_second(c)
            queue = sum(c.edge.getLastStepHaltingNumber(d + "in") for d in "NSEW")
            queue += len(c.simulation.getPendingVehicles())
            total += queue
            self.arrived += c.simulation.getArrivedNumber()
        self.phase = action
        self.queue_seconds += total
        return self.observe(), -total / 140, c.simulation.getTime() >= self.duration

    def message(self, text):
        self.connection.simulation.writeMessage(text)

    def close(self):
        if self.connection is not None:
            self.connection.close()
