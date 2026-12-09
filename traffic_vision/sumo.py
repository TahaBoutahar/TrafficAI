"""Run an Eclipse SUMO road scenario and adapt its edge readings to sensor data."""

from __future__ import annotations

import shutil
import subprocess
import xml.etree.ElementTree as ET
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EDGES = ("approach", "bottleneck", "downstream")


@dataclass(frozen=True)
class SumoScenario:
    duration_minutes: int = 720
    normal_vph: int = 700
    rush_vph: int = 1900
    rush_start_minutes: int = 480
    rush_duration_minutes: int = 120

    def validate(self) -> None:
        if self.duration_minutes < 60 or self.duration_minutes % 5:
            raise ValueError("Duration must be at least 60 minutes and divisible by 5")
        if self.normal_vph < 1 or self.rush_vph < 1:
            raise ValueError("Vehicle demand must be positive")
        if not 0 <= self.rush_start_minutes < self.duration_minutes:
            raise ValueError("Rush start must fall inside the simulation")
        if self.rush_duration_minutes < 5:
            raise ValueError("Rush duration must be at least five minutes")
        if self.rush_start_minutes + self.rush_duration_minutes > self.duration_minutes:
            raise ValueError("Rush period must fit inside the simulation")


def _write_xml(root: ET.Element, path: Path) -> None:
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _run(command: list[str], cwd: Path) -> None:
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(f"{command[0]} failed: {(completed.stderr or completed.stdout).strip()[-2000:]}")


def run_sumo(scenario: SumoScenario, output: str | Path = "outputs/sumo_demo") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run headless SUMO; return long-form edge measures and wide speed data."""
    scenario.validate()
    netconvert = shutil.which("netconvert")
    sumo = shutil.which("sumo")
    if not netconvert or not sumo:
        raise RuntimeError("Eclipse SUMO and netconvert must be installed and on PATH")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "scenario.json").write_text(json.dumps(asdict(scenario), indent=2), encoding="utf-8")
    source = ROOT / "sumo" / "scenario"
    _run([netconvert, "--node-files", str(source / "road.nod.xml"),
          "--edge-files", str(source / "road.edg.xml"), "--output-file", "road.net.xml"], output)

    end = scenario.duration_minutes * 60
    rush_start = scenario.rush_start_minutes * 60
    rush_end = min(end, rush_start + scenario.rush_duration_minutes * 60)
    route_root = ET.Element("routes")
    ET.SubElement(route_root, "vType", id="car", accel="2.6", decel="4.5",
                  sigma="0.5", length="5", minGap="2.5", maxSpeed="16.67")
    ET.SubElement(route_root, "route", id="main", edges=" ".join(EDGES))
    phases = ((0, rush_start, scenario.normal_vph),
              (rush_start, rush_end, scenario.rush_vph),
              (rush_end, end, scenario.normal_vph))
    for number, (begin, finish, vph) in enumerate(phases):
        if finish > begin:
            ET.SubElement(route_root, "flow", id=f"phase_{number}", type="car",
                          route="main", begin=str(begin), end=str(finish),
                          vehsPerHour=str(vph), departLane="best", departSpeed="max")
    _write_xml(route_root, output / "traffic.rou.xml")

    extra = ET.Element("additional")
    ET.SubElement(extra, "edgeData", id="sensors", file="edges.xml", freq="300",
                  excludeEmpty="false", withInternal="false")
    _write_xml(extra, output / "sensors.add.xml")
    config = ET.Element("configuration")
    inputs = ET.SubElement(config, "input")
    ET.SubElement(inputs, "net-file", value="road.net.xml")
    ET.SubElement(inputs, "route-files", value="traffic.rou.xml")
    ET.SubElement(inputs, "additional-files", value="sensors.add.xml")
    time = ET.SubElement(config, "time")
    ET.SubElement(time, "begin", value="0")
    ET.SubElement(time, "end", value=str(end))
    _write_xml(config, output / "demo.sumocfg")
    _run([sumo, "-c", "demo.sumocfg", "--no-step-log", "true",
          "--duration-log.disable", "true", "--seed", "42"], output)

    rows = []
    for interval in ET.parse(output / "edges.xml").getroot().findall("interval"):
        minute = int(float(interval.attrib["end"]) / 60)
        for edge in interval.findall("edge"):
            if edge.attrib.get("id") not in EDGES:
                continue
            speed_mps = float(edge.attrib.get("speed", "nan"))
            rows.append({"minute": minute, "edge": edge.attrib["id"],
                         "speed_mph": speed_mps * 2.2369362921,
                         "flow_veh_5min": int(edge.attrib.get("entered", "0"))
                         + int(edge.attrib.get("departed", "0")),
                         "occupancy_pct": float(edge.attrib.get("occupancy", "nan")),
                         "density_veh_km": float(edge.attrib.get("density", "nan"))})
    measures = pd.DataFrame(rows)
    if measures.empty:
        raise RuntimeError("SUMO produced no edge sensor readings")
    measures.to_csv(output / "edge_measures.csv", index=False)
    speeds = measures.pivot(index="minute", columns="edge", values="speed_mph").reindex(columns=EDGES)
    # End-of-interval timestamps: synthetic date, never confused with METR-LA.
    speeds.index = pd.Timestamp("2024-01-01") + pd.to_timedelta(speeds.index, unit="m")
    speeds.index.name = "timestamp"
    speeds.to_csv(output / "sensor_speeds.csv")
    return measures, speeds
