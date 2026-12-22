"""Two independent event classifiers. Neither receives driver identity or type."""

import xml.etree.ElementTree as ET
import torch
from torch import nn

from .violations import CENTRES, STOP_LINE, START, WEB

KINDS = ("speeding", "red_light")
MODEL = WEB / "violation_model.json"


def network():
    return nn.Sequential(
        nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1)
    )


def features(old, car, end, spacing=240, limit=50, signals=None):
    """Express speed relative to 50 km/h and time relative to red onset."""
    _, x, y, v, angle = car[:5]
    if angle not in (0, 90, 180, 270) or angle != old[4]:
        return
    axis = 2 if angle in (0, 180) else 1
    sign = 1 if angle in (180, 90) else -1
    move = (car[axis] - old[axis]) * sign
    shift = (limit - 50) / 3.6
    if max(v, old[3]) > 12.5 + shift:
        yield "speeding", [
            (old[3] - shift - 15) / 5,
            (v - shift - 15) / 5,
            (move - 2 * shift - 30) / 10,
            (v - old[3]) / 5,
            (move - old[3] - v) / 5,
        ]
    centre = round(car[axis] / spacing) * spacing
    if abs(centre) > spacing:
        return
    past = (car[axis] - centre) * sign + STOP_LINE
    if not (0 < past < move):
        return
    ns = ew = 42
    offset = 0
    if signals:
        index = 3 * (round(y / spacing) + 1) + round(x / spacing) + 1
        if not 0 <= index < 9:
            return
        ns, ew, offset = signals[f"J{index}"]
    cycle = ns + ew + 6
    green_start = ns + 3 if axis == 1 else 0
    phase = (end - offset - green_start) % cycle
    red_start = (ew if axis == 1 else ns) + 3
    yield "red_light", [
        (move - past) / 40,
        past / 40,
        old[3] / 20,
        v / 20,
        (phase - red_start) / 10,
    ]


def examples(file):
    """Reference uses 1 s lane transitions and speeds. Inputs use 2 s endpoints only."""
    records = {k: [] for k in KINDS}
    previous = middle = {}
    for _, step in ET.iterparse(file):
        if step.tag != "timestep":
            continue
        end = int(float(step.get("time")))
        current = {}
        for v in step:
            key = v.get("id")
            car = (
                key,
                round(float(v.get("x")) - 480, 1),
                round(480 - float(v.get("y")), 1),
                float(v.get("speed")),
                int(float(v.get("angle"))),
                v.get("lane"),
            )
            current[key] = car
            if end % 2 or key not in previous or key not in middle:
                continue
            old = previous[key]
            mid = middle[key]
            for kind, row in features(old, car, end):
                if kind == "speeding":
                    positive = min(old[3], mid[3], car[3]) * 3.6 > 55
                else:
                    positive = False
                    for a, b, t in [(old, mid, end - 1), (mid, car, end)]:
                        if a[5].startswith("J") and a[5] != b[5]:
                            positive = (t + (45 if a[5][2] in "EW" else 0)) % 90 >= 45
                records[kind].append(row + [float(positive)])
        previous, middle = middle, current
        step.clear()
    return records


@torch.inference_mode()
def classify(frames, model):
    grouped = {k: [] for k in KINDS}
    previous = {}
    for index, (_, cars) in enumerate(frames):
        current = {car[0]: car for car in cars}
        for vehicle, car in current.items():
            if vehicle not in previous:
                continue
            old = previous[vehicle]
            for kind, row in features(old, car, START + 2 * index):
                grouped[kind].append((row, old, car, index * 2))
        previous = current
    output = []
    last = {}
    for kind, items in grouped.items():
        if not items:
            continue
        net = network()
        net.load_state_dict(
            {k: torch.tensor(v) for k, v in model[kind]["weights"].items()}
        )
        scores = net(torch.tensor([r[0] for r in items])).sigmoid().flatten().tolist()
        for (row, old, car, t), score in zip(items, scores):
            if score < model[kind]["threshold"]:
                continue
            vehicle, x, y, v, angle = car
            j = (
                3 * min(range(3), key=lambda i: abs(y - CENTRES[i]))
                + min(range(3), key=lambda i: abs(x - CENTRES[i]))
                + 1
            )
            case = dict(
                type=kind,
                time=t,
                id=vehicle,
                junction=j,
                kmh=round(v * 3.6, 2),
                previous=round(old[3] * 3.6, 2),
                direction={180: "North", 0: "South", 90: "West", 270: "East"}[angle],
                score=round(score, 4),
                status="review_required",
            )
            if kind == "speeding":
                # Group overlapping samples into a single speeding episode.
                if min(case["kmh"], case["previous"]) <= 55:
                    continue
                prior = last.get(vehicle, -10)
                last[vehicle] = t
                if t - prior <= 2:
                    continue
                case["limit"] = 50
            else:
                phase = (START + t + (45 if angle in (90, 270) else 0)) % 90
                if phase < 45:
                    continue
                case.update(
                    before_line=round(row[0] * 40, 1),
                    past_line=round(row[1] * 40, 1),
                    transition=phase < 47,
                )
            output.append(case)
    return sorted(output, key=lambda c: c["time"])
