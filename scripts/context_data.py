"""Aggregate only completed five-minute windows, with a measured queue and signal snapshot."""

from concurrent.futures import ProcessPoolExecutor
import xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np
from scripts.context_runs import CONTEXT, NETWORKS, TRAIN, VALID, TEST, DEMO
from scripts.network_samples import network


def build(task):
    city, seed = task
    folder = CONTEXT / city / str(seed)
    path = folder / "context.npz"
    if path.exists():
        return
    assert (folder / "complete").exists()
    tree, sites, edges = network(city)
    idx = {site: i for i, site in enumerate(sites)}
    incoming = {e: idx[site] for e, (_, site) in edges.items()}
    shape = (len(sites), 36)
    seconds = np.zeros(shape)
    distance = np.zeros(shape)
    density = np.zeros(shape)
    lengths = np.zeros(len(sites))
    lanes = {}
    for edge in tree.iter("edge"):
        if edge.get("id") not in incoming:
            continue
        j = incoming[edge.get("id")]
        for lane in edge.findall("lane"):
            lanes[lane.get("id")] = j
            lengths[j] += float(lane.get("length")) / 1000
    for _, step in ET.iterparse(folder / "edges.xml"):
        if step.tag != "interval":
            continue
        t = int(float(step.get("begin")) // 300)
        for e in step:
            j = incoming.get(e.get("id"))
            if j is None:
                continue
            w = float(e.get("sampledSeconds"))
            seconds[j, t] += w
            distance[j, t] += w * float(e.get("speed", 0))
        step.clear()
    speed = distance / np.maximum(seconds, 1e-8) * 2.236936
    density = seconds / 300 / np.maximum(lengths[:, None], 1e-8)
    queues = np.zeros((len(sites), 360))
    for _, step in ET.iterparse(folder / "queues.xml"):
        if step.tag != "data":
            continue
        t = int(float(step.get("timestep")) // 30)
        for lane in step.iter("lane"):
            j = lanes.get(lane.get("id"))
            if j is not None:
                queues[j, t] = max(queues[j, t], float(lane.get("queueing_length")))
        step.clear()
    # Map each approach to the actual controller and its movement indices.
    controllers = defaultdict(lambda: defaultdict(set))
    for c in tree.iter("connection"):
        j = incoming.get(c.get("from"))
        if j is not None and c.get("tl"):
            controllers[c.get("tl")][j].add(int(c.get("linkIndex")))
    green = np.full((len(sites), 360), -1.0)
    phase = np.full(shape, -1.0)
    for _, signal in ET.iterparse(folder / "tls.xml"):
        if signal.tag != "tlsState":
            continue
        t = int(float(signal.get("time")))
        if t % 30 == 29:
            for j, links in controllers.get(signal.get("id"), {}).items():
                state = signal.get("state")
                green[j, t // 30] = sum(state[k] in "Gg" for k in links) / len(links)
                phase[j, t // 300] = int(signal.get("phase"))
        signal.clear()
    xy = np.array(list(sites.values()))
    dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    nearest = dist.argsort(1)[:, :3]
    q = queues.reshape(*shape, 10).mean(-1)
    neighbors = []
    for a in (speed, density, q):
        mask = seconds[nearest] > 0
        neighbors.append((a[nearest] * mask).sum(1) / mask.sum(1).clip(min=1))
    fields = np.stack(
        [
            speed,
            density,
            q,
            green[:, 9::10],
            green.reshape(*shape, 10).mean(-1),
            phase,
            *neighbors,
        ],
        -1,
    )
    np.savez(path, values=fields.astype("f"), valid=seconds > 0, sites=list(sites))
    print(city, seed, int((seconds > 0).all(1).sum()), round(q.max(), 1), flush=True)


if __name__ == "__main__":
    tasks = [
        (city, seed)
        for seed in [DEMO] + TRAIN + VALID + TEST
        for city in NETWORKS
        if (CONTEXT / city / str(seed) / "complete").exists()
    ]
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, tasks))
