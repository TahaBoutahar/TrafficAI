"""Offline fitted double Q-learning for choosing a forecast filter at each horizon.

Traffic is exogenous. A filtering decision changes the previous-action component
of the next state. Its switching cost discourages jitter between adjacent forecasts.
"""

from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

LAGS = (3, 6, 12)
ACTIONS = (
    "Direct",
    "Light smoothing",
    "Strong smoothing",
    "Median filter",
    "Hourly blend",
    "Error correction",
    "Junction blend",
)
COST = 0.025  # mph equivalent
DISCOUNT = 0.8


def ema(x, alpha):
    history = [x[:, 0]]
    for v in x[:, 1:].unbind(1):
        history.append(alpha * v + (1 - alpha) * history[-1])
    return torch.stack(history, 1)


@torch.no_grad()
def observations(model, values, prior):
    """values is [site,time,feature]. Never access future values at decision time."""
    x = values[:, :, 0]

    def forecast(series):
        windows = series.unfold(1, 12, 1)
        return model(windows.reshape(-1, 12, 1) / 40).reshape(len(x), -1, 3) * 40

    raw = forecast(x)
    median = F.pad(x, (2, 0), mode="replicate").unfold(1, 3, 1).median(-1).values
    hour = x.unfold(1, 12, 1)
    mean = hour.mean(-1, keepdim=True)
    actual = x[:, 11:]
    error = torch.zeros_like(raw)
    known = torch.zeros_like(raw)
    for i, lag in enumerate(LAGS):
        # The first forecast at index 0 becomes verifiable only at index lag.
        error[:, lag:, i] = actual[:, lag:] - raw[:, :-lag, i]
        known[:, lag:, i] = 1
    bias = ema(error, 0.3)
    historical = prior[:, None, None].expand_as(raw)
    options = torch.stack(
        [
            raw,
            forecast(ema(x, 0.55)),
            forecast(ema(x, 0.2)),
            forecast(median),
            (raw + mean) / 2,
            raw + 0.6 * bias,
            (raw + 2 * historical) / 3,
        ],
        -1,
    ).clamp_min(0)
    now = values[:, 11:]
    local = torch.cat(
        [
            now,
            now[:, :, :3] - values[:, 10:-1, :3],
            mean,
            hour.std(-1, keepdim=True),
            hour.amin(-1, keepdim=True),
            hour.amax(-1, keepdim=True),
            raw,
            bias,
            error,
        ],
        -1,
    )
    horizon = F.one_hot(torch.arange(3)).float().expand(*raw.shape, 3)
    state = torch.cat(
        [
            local.unsqueeze(2).expand(-1, -1, 3, -1),
            horizon,
            known.unsqueeze(-1),
            error.unsqueeze(-1),
            bias.unsqueeze(-1),
            raw.unsqueeze(-1),
            options - raw.unsqueeze(-1),
        ],
        -1,
    )
    return state, options


def targets(x):
    index = torch.arange(11, x.shape[1])[:, None] + torch.tensor(LAGS)
    return x[:, index.clamp_max(x.shape[1] - 1)], (index < x.shape[1]).expand(
        len(x), -1, -1
    )


class ContextQ(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(
            nn.Linear(width, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, len(ACTIONS)),
        )

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-5, 5))


@torch.no_grad()
def select(policy, state, options):
    scores = policy(state)
    previous = torch.zeros_like(scores[:, 0, :, 0], dtype=torch.long)
    actions = []
    for q in scores.unbind(1):
        previous = (q + COST * F.one_hot(previous, len(ACTIONS))).argmax(-1)
        actions.append(previous)
    actions = torch.stack(actions, 1)
    return options.gather(-1, actions.unsqueeze(-1)).squeeze(-1), actions


def errors(pred, y, mask):
    return ((pred - y).abs() * mask).sum((0, 1)) / mask.sum((0, 1))


def fit(train, validation, rounds=80):
    state, options, y, valid = train
    policy = ContextQ(state.shape[-1])
    current = state[valid]
    policy.center.copy_(current.mean(0))
    policy.scale.copy_(current.std(0).clamp_min(0.01))
    target = deepcopy(policy).requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=0.001)
    # All candidate forecasts can be scored on the same traffic history.
    losses = (options[valid] - y[valid][:, None]).abs()
    reward = losses[:, :1] - losses
    following = state.roll(-1, 1)[valid]
    keep = valid.roll(-1, 1)[valid].float()[:, None]
    switch = COST * (1 - torch.eye(len(ACTIONS)))
    trace = []
    best = float("inf")
    for epoch in range(1, rounds + 1):
        for ids in torch.randperm(len(current)).split(256):
            with torch.no_grad():
                # Row a represents taking a now, so the next switch costs depend on a.
                nxt = following[ids]
                greedy = (policy(nxt)[:, None, :] - switch).argmax(-1, keepdim=True)
                future = (
                    (target(nxt)[:, None, :] - switch).gather(-1, greedy).squeeze(-1)
                )
                goal = reward[ids] + DISCOUNT * keep[ids] * future
            loss = F.smooth_l1_loss(policy(current[ids]), goal)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
            opt.step()
        if epoch % 4 == 0:
            target.load_state_dict(policy.state_dict())
        scores = [
            errors(select(policy, s, o)[0], a, m).mean().item()
            for s, o, a, m in validation
        ]
        score = sum(scores) / len(scores)
        trace.append(score)
        if score < best:
            best, chosen, weights = score, epoch, deepcopy(policy.state_dict())
    policy.load_state_dict(weights)
    return policy.eval(), chosen, trace
