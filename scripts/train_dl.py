"""Train a compact LSTM on SUMO speeds; expose epochs and predictions in SUMO."""

import argparse
import json
import signal
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from traffic_vision.learning import SpeedLSTM
from traffic_vision.sumo_control import traci_module
from traffic_vision.training_trace import start_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="outputs/sumo_demo/sensor_speeds.csv")
    p.add_argument("--config", default="outputs/sumo_demo/demo.sumocfg")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--output", default="outputs/dl")
    args = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    data = pd.read_csv(args.data, index_col=0, parse_dates=True)
    if (
        len(data) < 120
        or not data.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=5)).all()
    ):
        raise ValueError("Need at least 120 continuous five-minute samples")
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    output = start_run(args.output, vars(args), [args.data])
    shutil.copyfile(args.data, output / "sensor_speeds.csv")
    scenario = Path(args.data).with_name("scenario.json")
    if scenario.exists():
        shutil.copyfile(scenario, output / "scenario.json")
    n = len(data)
    train_end, val_end = int(n * 0.7), int(n * 0.8)
    samples = {k: [] for k in ("train", "val", "test")}
    for sensor in data.columns:
        raw = data[sensor].to_numpy(dtype=float)
        if not np.isfinite(raw).all():
            raise ValueError("Resolve missing SUMO readings before LSTM training")
        for t in range(11, n - 12):
            split = (
                "train"
                if t + 12 < train_end
                else (
                    "val"
                    if t >= train_end and t + 12 < val_end
                    else "test" if t >= val_end else None
                )
            )
            if split:
                samples[split].append(
                    (
                        raw[t - 11 : t + 1] / 40,
                        raw[[t + 3, t + 6, t + 12]] / 40,
                        raw[t],
                        str(sensor),
                        str(data.index[t]),
                    )
                )
    if any(not v for v in samples.values()):
        raise ValueError(
            "More data is needed for chronological train/validation/test windows"
        )
    tensors = {
        k: (
            torch.tensor(np.array([r[0] for r in rows]), dtype=torch.float32).unsqueeze(
                -1
            ),
            torch.tensor(np.array([r[1] for r in rows]), dtype=torch.float32),
        )
        for k, rows in samples.items()
    }
    model = SpeedLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best = float("inf")
    history = []
    c = None
    try:
        if args.gui:
            traci = traci_module()
            config = Path(args.config).resolve()
            for name in (
                "road.net.xml",
                "traffic.rou.xml",
                "sensors.add.xml",
                config.name,
            ):
                shutil.copyfile(config.parent / name, output / name)
            options = [
                "-c",
                str((output / config.name).resolve()),
                "--seed",
                "42",
                "--start",
                "--quit-on-end",
                "--no-step-log",
                "true",
                "--window-size",
                "1100,760",
            ]
            traci.start(["sumo-gui", *options], label="dl")
            c = traci.getConnection("dl")
        for epoch in range(args.epochs):
            model.train()
            x, y = tensors["train"]
            loss = torch.nn.functional.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                vx, vy = tensors["val"]
                validation = float(torch.nn.functional.mse_loss(model(vx), vy))
            history.append(
                dict(
                    epoch=epoch + 1,
                    train_mse=float(loss.detach()) * 1600,
                    val_mse=validation * 1600,
                )
            )
            (output / "training.json").write_text(json.dumps(history, indent=2))
            if validation < best:
                best = validation
                torch.save(model.state_dict(), output / "lstm.pt")
            if c:
                c.simulationStep()
                time.sleep(0.12)
                c.simulation.writeMessage(f"LSTM TRAIN {history[-1]}")
        model.load_state_dict(torch.load(output / "lstm.pt", weights_only=True))
        model.eval()
        with torch.no_grad():
            pred = model(tensors["test"][0]).numpy() * 40
        actual = tensors["test"][1].numpy() * 40
        predictions = []
        for i, sample in enumerate(samples["test"]):
            for j, horizon in enumerate((15, 30, 60)):
                predictions.append(
                    dict(
                        sensor=sample[3],
                        forecast_origin=sample[4],
                        horizon_minutes=horizon,
                        actual=float(actual[i, j]),
                        prediction=float(pred[i, j]),
                        baseline=float(sample[2]),
                    )
                )
        pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
        rows = []
        for j, horizon in enumerate((15, 30, 60)):
            for name, values in [
                ("lstm", pred[:, j]),
                ("persistence", np.array([r[2] for r in samples["test"]])),
            ]:
                for sensor in data.columns:
                    mask = np.array([r[3] == sensor for r in samples["test"]])
                    error = values[mask] - actual[mask, j]
                    rows.append(
                        dict(
                            sensor=sensor,
                            horizon_minutes=horizon,
                            model=name,
                            mae=float(abs(error).mean()),
                            rmse=float(np.sqrt((error**2).mean())),
                            samples=int(mask.sum()),
                        )
                    )
        pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
        (output / "training.json").write_text(json.dumps(history, indent=2))
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
        if c:
            c.simulation.writeMessage(
                "LSTM trained. Replaying SUMO with forecasts every five minutes. Forecasts are illustrative on this training scenario."
            )
            # Sync held-out predictions to their original five-minute forecast origins.
            c.load(options)
            c.simulationStep(val_end * 300)
            for t in range(val_end, n - 12):
                c.simulationStep((t + 1) * 300)
                for sensor in data.columns:
                    values = [
                        r
                        for r in predictions
                        if r["sensor"] == sensor
                        and r["forecast_origin"] == str(data.index[t])
                    ]
                    speeds = " / ".join(f"{r['prediction']:.1f}" for r in values)
                    c.simulation.writeMessage(f"{sensor} +15/30/60 min {speeds} mph")
                time.sleep(0.65)
    finally:
        if c:
            c.close()


if __name__ == "__main__":
    main()
