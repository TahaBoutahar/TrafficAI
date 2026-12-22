"""Learn which speed samples to smooth before forecasting. No signal actions."""

from collections import deque
import hashlib

import numpy as np
import torch

from .learning import SpeedLSTM

MODES = ("Direct", "Smoothed")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_predictor(path):
    model = SpeedLSTM()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


class Analyst:
    def __init__(self):
        self.raw = deque(maxlen=12)
        self.selected = deque(maxlen=12)

    def state(self, speed):
        values = np.array([*list(self.raw)[-11:], speed])
        previous = self.raw[-1] if self.raw else speed
        last = self.selected[-1] if self.selected else speed
        return (
            np.array(
                [
                    speed,
                    previous,
                    values.mean(),
                    values.std(),
                    speed - previous,
                    values.min(),
                    values.max(),
                    last,
                    np.mean(self.selected) if self.selected else speed,
                ],
                dtype=np.float32,
            )
            / 40
        )

    def append(self, speed, action):
        self.raw.append(speed)
        value = (speed + self.selected[-1]) / 2 if action and self.selected else speed
        self.selected.append(value)
        return value

    @torch.inference_mode()
    def forecasts(self, model):
        if len(self.raw) < 12 or model is None:
            return None, None
        x = torch.tensor([list(self.selected), list(self.raw)], dtype=torch.float32)
        output = model(x.unsqueeze(-1) / 40) * 40
        if not torch.isfinite(output).all() or output.min() < 0:
            return None, None
        return output.tolist()

    @torch.inference_mode()
    def analyze(self, speed, policy, model):
        state = self.state(speed)
        scores = (
            policy(torch.from_numpy(state)).tolist() if policy is not None else None
        )
        if scores is not None and not np.isfinite(scores).all():
            scores = None
        action = int(np.argmax(scores)) if scores else 0
        value = self.append(speed, action)
        prediction, baseline = self.forecasts(model)
        return dict(
            observed=speed,
            change=float(state[4] * 40) if len(self.raw) > 1 else None,
            average=float(state[2] * 40),
            volatility=float(state[3] * 40),
            mode=MODES[action] if scores else "Direct fallback",
            q=scores,
            selected=value,
            history=list(self.selected),
            forecast=prediction,
            baseline=baseline,
        )
