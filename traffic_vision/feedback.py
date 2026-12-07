from __future__ import annotations

import json
from collections import Counter
from urllib.error import URLError
from urllib.request import Request, urlopen


def measured_summary(report: dict, vehicles: list[dict], tickets: list[dict]) -> dict:
    speeds = [float(row.get("max_speed_kmh", 0) or 0) for row in vehicles]
    return {
        "frames": report.get("frames", 0),
        "vehicles": report.get("vehicles", 0),
        "vehicle_classes": report.get("classes", {}),
        "vehicle_states": report.get("states", {}),
        "line_crossings": report.get("line_crossings", 0),
        "ticket_candidates": report.get("ticket_candidates", 0),
        "ticket_types": report.get("ticket_types", {}),
        "metric_calibration": report.get("metric_calibration", False),
        "maximum_measured_speed_kmh": max(speeds, default=0.0),
        "average_track_max_speed_kmh": sum(speeds) / len(speeds) if speeds else 0.0,
        "review_statuses": dict(Counter(row.get("status", "unknown") for row in tickets)),
    }


def deterministic_feedback(summary: dict) -> str:
    lines = [
        f"Processed **{summary['frames']} frames** and tracked **{summary['vehicles']} vehicle IDs**.",
        f"Vehicle mix: **{summary['vehicle_classes'] or 'none'}**.",
        f"Observed states: **{summary['vehicle_states'] or 'none'}**.",
        f"Ticket candidates requiring review: **{summary['ticket_candidates']}**.",
    ]
    if summary["metric_calibration"]:
        lines.append(
            f"Highest calibrated track speed: **{summary['maximum_measured_speed_kmh']:.1f} km/h**."
        )
    else:
        lines.append(
            "Speed is **not metrically calibrated**, so displayed km/h values must not be used for enforcement."
        )
    return "\n\n".join(lines)


def ollama_feedback(summary: dict, model: str, timeout: float = 60.0) -> str:
    prompt = (
        "You are a traffic-operations analyst. Give concise dashboard feedback from the JSON below. "
        "Do not invent detections, laws, causes, identities, or speeds. Never recalculate speed from imagery. "
        "If metric_calibration is false, explicitly say speed is only approximate and cannot support a ticket. "
        "Mention congestion/state mix, notable observations, data limitations, and practical next checks. "
        "All ticket candidates require human review.\n\n" + json.dumps(summary, indent=2)
    )
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }).encode("utf-8")
    request = Request(
        "http://127.0.0.1:11434/api/chat", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"Ollama is unavailable: {error}") from error
    content = result.get("message", {}).get("content", "").strip()
    if not content:
        raise RuntimeError("Ollama returned an empty response")
    return content
