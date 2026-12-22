"""Prepare time series and two-second classification intervals for each seed."""

from concurrent.futures import ProcessPoolExecutor
import random
import xml.etree.ElementTree as ET
import numpy as np
from scripts.network_runs import ROOT, TEMPLATE, NETWORKS, SPLIT, START


def network(city):
    tree = ET.parse(TEMPLATE / city / "network.xml")
    sites = {
        j.get("id"): [float(j.get("x")), float(j.get("y"))]
        for j in tree.iter("junction")
        if j.get("type", "").startswith("traffic_light")
    }
    edges = {}
    for e in tree.iter("edge"):
        if e.get("to") in sites:
            edges[e.get("id")] = (len(edges), e.get("to"))
    return tree, sites, edges


def series(folder, sites, edges):
    x = np.zeros((36, len(sites), 2))
    indices = {k: i for i, k in enumerate(sites)}
    for _, step in ET.iterparse(folder / "edges.xml"):
        if step.tag != "interval":
            continue
        t = int(float(step.get("begin")) // 300)
        for e in step:
            edge = edges.get(e.get("id"))
            if not edge:
                continue
            i = indices[edge[1]]
            w = float(e.get("sampledSeconds"))
            x[t, i, 0] += float(e.get("speed", 0)) * w
            x[t, i, 1] += w
        step.clear()
    x = x[:, (x[:, :, 1] > 0).all(0)]
    return (x[:, :, 0] / x[:, :, 1] * 2.236936).T.astype("f")


def samples(folder, tree, seed, demo=False):
    lanes = {
        l.get("id"): (float(l.get("speed")), float(l.get("length")))
        for l in tree.iter("lane")
    }
    links = {
        (c.get("from") + "_" + c.get("fromLane"), c.get("via")): (
            c.get("tl"),
            int(c.get("linkIndex")),
        )
        for c in tree.iter("connection")
        if c.get("tl")
    }
    states = {}
    for _, s in ET.iterparse(folder / "tls.xml"):
        if s.tag == "tlsState":
            t = int(float(s.get("time")))
            if t >= START - 90:
                states[t, s.get("id")] = s.get("state")
            s.clear()
    rng = random.Random(seed + 9000)
    ids = {}
    frames = []
    old = {}
    rows = {"speeding": [], "red_light": []}
    evidence = {k: [] for k in rows}
    for _, step in ET.iterparse(folder / "cars.xml"):
        if step.tag != "timestep":
            continue
        sec = int(float(step.get("time")))
        t = sec - START
        now = {ids.setdefault(v.get("id"), len(ids) + 1): v.attrib for v in step}
        step.clear()
        if t % 2:
            mid = now
            continue
        assert t == 2 * len(frames)
        cars = []
        for i, a in now.items():
            v = float(a["speed"])
            if demo:
                x, y = float(a["x"]), float(a["y"])
                cars.append(
                    [i, round(x, 1), round(y, 1), v, int(a["type"].startswith("bus"))]
                )
            if i not in old or i not in mid:
                continue
            b, m = old[i], mid[i]
            lane = b["lane"]
            if lane.startswith(":"):
                continue
            limit, length = lanes[lane]
            u = float(b["speed"])
            start = float(b["pos"])
            # Simulate sensor uncertainty for the detector only.
            p, q = u + rng.gauss(0, 0.55), v + rng.gauss(0, 0.55)
            if lane == m["lane"] == a["lane"]:
                if max(u, v) * 3.6 < limit * 3.6 - 8:
                    continue
                move = float(a["pos"]) - start + rng.gauss(0, 0.65)
                shift = limit - 50 / 3.6
                row = [
                    (p - shift - 15) / 5,
                    (q - shift - 15) / 5,
                    (move - 2 * shift - 30) / 10,
                    (q - p) / 5,
                    (move - p - q) / 5,
                ]
                kind = "speeding"
                label = min(u, v, float(m["speed"])) * 3.6 > limit * 3.6 + 5
                if demo:
                    info = dict(limit=round(limit * 3.6, 2))
            else:
                first = m["lane"] != lane
                crossing = m if first else a
                link = links.get((lane, crossing["lane"]))
                if not link:
                    continue
                tl, k = link
                at = sec - int(first)

                def red(second):
                    state = states.get((second, tl), "")
                    return k < len(state) and state[k] == "r"

                label = red(at)
                # Input is time since red at interval END, not at crossing.
                age = 0
                if red(sec):
                    while age < 60 and red(sec - age - 1):
                        age += 1
                else:
                    age = -1 if states[sec, tl][k].lower() == "y" else -10
                before = length - start
                after = float(crossing["pos"]) + (v if first else 0)
                row = [
                    (before + rng.gauss(0, 0.5)) / 40,
                    (after + rng.gauss(0, 0.5)) / 40,
                    p / 20,
                    q / 20,
                    (age + rng.gauss(0, 0.8)) / 10,
                ]
                kind = "red_light"
                if demo:
                    info = dict(
                        before_line=round(before, 1),
                        past_line=round(after, 1),
                        transition=not red(sec - 2) or not red(sec),
                        signal_red=label,
                    )
            rows[kind].append(row + [int(label)])
            if demo:
                direction = ["South", "West", "North", "East"][
                    round(float(b["angle"]) / 90) % 4
                ]
                case = dict(
                    type=kind,
                    time=t,
                    id=i,
                    kmh=round(v * 3.6, 2),
                    previous=round(u * 3.6, 2),
                    direction=direction,
                    status="review_required",
                    **info,
                )
                evidence[kind].append((case, x, y))
        frames.append([None, cars])
        old = now
    assert len(frames) == 901
    return (
        {k: np.asarray(v, dtype="f").reshape(-1, 6) for k, v in rows.items()},
        frames,
        evidence,
    )


def build(task):
    city, seed = task
    folder = ROOT / city / str(seed)
    if (folder / "intervals.npz").exists():
        return
    assert (folder / "complete").exists()
    tree, sites, edges = network(city)
    x = series(folder, sites, edges)
    rows, _, _ = samples(folder, tree, seed)
    np.savez(folder / "intervals.npz", speeds=x, **rows)
    print(
        city,
        seed,
        x.shape,
        [(k, len(v), int(v[:, -1].sum())) for k, v in rows.items()],
        flush=True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                build,
                [
                    (city, seed)
                    for group in list(SPLIT.values())[:3]
                    for seed in group
                    for city in NETWORKS
                    if (ROOT / city / str(seed) / "complete").exists()
                ],
            )
        )
