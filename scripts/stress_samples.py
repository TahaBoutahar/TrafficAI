"""Corrupt observations only. Keep independent one-second ground truth."""

import json
import random
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.stress_data import ROOT, SPLIT
from traffic_vision.violation_ml import features, KINDS


def observe(car, rng, noise):
    if rng.random() < noise["drop"]:
        return None
    x, y, v, angle, lane = car
    return (
        None,
        x + rng.gauss(0, noise["position"]),
        y + rng.gauss(0, noise["position"]),
        max(0, v + rng.gauss(0, noise["speed"])),
        angle,
    )


def build(seed):
    folder = ROOT / str(seed)
    params = json.loads((folder / "settings.json").read_text())
    spacing = params["spacing"]
    limit = params["limit"]
    rng = random.Random(seed + 100000)
    noise = dict(
        position=rng.uniform(0.35, 2),
        speed=rng.uniform(0.35, 1.6),
        drop=rng.uniform(0.02, 0.13),
        clock=rng.uniform(0.15, 1.25),
    )
    tls = {
        (int(float(e.get("time"))), e.get("id")): e.get("state")
        for e in ET.parse(folder / "tls.xml").iter("tlsState")
    }
    records = {k: [] for k in KINDS}
    missed = {k: 0 for k in KINDS}
    old = middle = observed = {}
    for _, step in ET.iterparse(folder / "cars.xml"):
        if step.tag != "timestep":
            continue
        t = int(float(step.get("time")))
        now = {
            v.get("id"): (
                float(v.get("x")) - 2 * spacing,
                2 * spacing - float(v.get("y")),
                float(v.get("speed")),
                int(float(v.get("angle"))),
                v.get("lane"),
            )
            for v in step
        }
        step.clear()
        if t % 2:
            middle = now
            continue
        noisy = {i: observe(c, rng, noise) for i, c in now.items()}
        for i in now:
            if i not in old or i not in middle:
                continue
            a, b, c = old[i], middle[i], now[i]
            red = False
            for start, finish, second in ((a, b, t - 1), (b, c, t)):
                lane = start[4]
                if lane.startswith("J") and lane != finish[4]:
                    red |= tls[second, lane[:2]]["NESW".index(lane[2])] == "r"
            labels = dict(
                speeding=min(a[2], b[2], c[2]) * 3.6 > limit + 5, red_light=red
            )
            rows = {}
            if observed[i] and noisy[i]:
                rows = dict(
                    features(
                        observed[i],
                        noisy[i],
                        t + rng.gauss(0, noise["clock"]),
                        spacing,
                        limit,
                        params["signals"],
                    )
                )
            for k, label in labels.items():
                if k in rows:
                    records[k].append(rows[k] + [float(label)])
                elif label:
                    missed[k] += 1
        old, observed = now, noisy
    np.savez(
        folder / "samples.npz",
        **{k: np.asarray(v, dtype=np.float32) for k, v in records.items()},
    )
    (folder / "noise.json").write_text(json.dumps(dict(noise=noise, missed=missed)))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build, sum(SPLIT.values(), [])))
