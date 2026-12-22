"""Run existing models offline on the network recordings from city_networks."""

import argparse, gzip, json
import xml.etree.ElementTree as ET
import numpy as np
import torch
from scripts.network_runs import ROOT, NETWORKS, SPLIT, END
from scripts.network_samples import network as layout, samples
from scripts.run_supervisor import load_models
from scripts.train_blockage import network
from traffic_vision.violation_ml import MODEL, network as detector
from traffic_vision.supervisor import checkpoint
from traffic_vision.traffic_analyst import Analyst


def forecasts(folder, edges, sites, directory):
    x = np.zeros((180, len(edges), 5), dtype=np.float32)
    weights = np.zeros(x.shape[:2])
    for _, interval in ET.iterparse(folder / "edges.xml"):
        if interval.tag != "interval":
            continue
        t = int(float(interval.get("begin")) / 30)
        t -= (END - 5400) // 30
        if t < 0:
            interval.clear()
            continue
        for e in interval:
            if e.get("id") not in edges:
                continue
            i = edges[e.get("id")][0]
            weights[t, i] = float(e.get("sampledSeconds"))
            x[t, i] = [
                float(e.get("speed", 0)) / 14,
                float(e.get("density", 0)) / 100,
                float(e.get("waitingTime", 0)) / 600,
                float(e.get("left", 0)) / 20,
                (float(e.get("entered", 0)) + float(e.get("departed", 0))) / 20,
            ]
        interval.clear()
    path = checkpoint("outputs/blockage", "results.json")
    net = network()
    net.load_state_dict(torch.load(path.with_name("blockage.pt"), weights_only=True))
    windows = np.stack(
        [
            x[i - 4 : i].transpose(1, 0, 2).reshape(len(edges), 20)
            for i in range(120, 181)
        ]
    )
    risks = (
        net(torch.from_numpy(windows)).sigmoid().numpy()
        >= json.loads(path.read_text())["thresholds"]
    )
    policy, model = load_models(argparse.Namespace(dl=directory, drl=directory), [], [])
    assert policy is not None and model is not None
    readings = [[] for _ in range(18)]
    warnings = []
    valid = []
    for site in sites:
        ids = [i for i, s in edges.values() if s == site]
        w = weights[:, ids]
        sums = w.reshape(18, -1).sum(1)
        if not sums.all():
            continue
        valid.append(site)
        speeds = (w * x[:, ids, 0]).reshape(18, -1).sum(1) * 14 * 2.236936 / sums
        agent = Analyst()
        for batch, speed in zip(readings, speeds):
            r = agent.analyze(float(speed), policy, model)
            batch.append(
                {
                    k: r[k]
                    for k in [
                        "observed",
                        "change",
                        "mode",
                        "selected",
                        "forecast",
                        "baseline",
                    ]
                }
            )
        warnings.append((risks[:, ids] & (w[119:, :, None] > 0)).any(1))
    return valid, readings, np.stack(warnings, 1).astype(int).tolist()


def vehicles(folder, tree, signals, directory, seed):
    rows, frames, evidence = samples(folder, tree, seed, demo=True)
    cases = []
    model = json.loads((directory / "detectors.json").read_text())
    for kind, items in evidence.items():
        net = detector()
        net.load_state_dict(
            {k: torch.tensor(v) for k, v in model[kind]["weights"].items()}
        )
        last = {}
        scores = net(torch.from_numpy(rows[kind][:, :5])).sigmoid().flatten().tolist()
        for (c, x, y), score in zip(items, scores):
            if score < model[kind]["threshold"]:
                continue
            # Evidence checks are for the review queue only, never test scores.
            if kind == "red_light":
                if not c["signal_red"]:
                    continue
            else:
                if min(c["kmh"], c["previous"]) <= c["limit"] + 5:
                    continue
                prior = last.get(c["id"], -10)
                last[c["id"]] = c["time"]
                if c["time"] - prior <= 2:
                    continue
            c.update(
                score=round(score, 4),
                junction=1
                + min(
                    range(len(signals)),
                    key=lambda j: (signals[j][0] - x) ** 2 + (signals[j][1] - y) ** 2,
                ),
            )
            cases.append(c)
    return frames, sorted(cases, key=lambda c: c["time"])


@torch.inference_mode()
def pack(city):
    seed = SPLIT["demo"][0]
    folder = ROOT / city / str(seed)
    directory = ROOT / city / "tuned"
    tree, sites, edges = layout(city)
    roads = [
        [
            [round(float(v), 1) for v in point.split(",")[:2]]
            for point in lane.get("shape").split()
        ]
        for lane in tree.iter("lane")
        if lane.get("shape")
    ]
    valid, readings, risk = forecasts(folder, edges, sites, directory)
    signals = [sites[s] for s in valid]
    print(city, len(valid), len(sites), flush=True)
    frames, cases = vehicles(folder, tree, signals, directory, seed)
    data = dict(
        signals=signals,
        roads=roads,
        frames=frames,
        risk=risk,
        readings=readings,
        city_forecast=True,
        violation_ml=3,
        cases=cases,
        blocks=[],
        settings={},
        seed=seed,
        evaluation=json.loads((directory / "report.json").read_text()),
    )
    target = directory / (city + ".gz")
    target.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":")).encode(), compresslevel=5, mtime=0
        )
    )
    print(city, len(cases), sum(c["type"] == "red_light" for c in cases), flush=True)


def publish():
    summary = {}
    for city in NETWORKS:
        directory = ROOT / city / "tuned"
        report = json.loads((directory / "report.json").read_text())
        summary[city] = dict(
            name=city.capitalize(),
            **report["forecast"]["overall"],
            **{k: r["test"]["f1"] for k, r in report["violations"].items()},
        )
        MODEL.with_name(city + ".gz").write_bytes(
            (directory / (city + ".gz")).read_bytes()
        )
    MODEL.with_name("city_scores.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for city in NETWORKS:
        pack(city)
    publish()
