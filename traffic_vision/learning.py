"""Compact LSTM forecasting and replay-buffer DQN models."""

from collections import deque
import random

import numpy as np
import torch
from torch import nn


class SpeedLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, batch_first=True)
        self.head = nn.Linear(32, 3)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1])


class DQN:
    def __init__(self, seed=42):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.net = nn.Sequential(
            nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2)
        )
        self.target = nn.Sequential(
            nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2)
        )
        self.target.load_state_dict(self.net.state_dict())
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)
        self.memory = deque(maxlen=20000)
        self.updates = 0

    def action(self, state, epsilon=0):
        if self.rng.random() < epsilon:
            return self.rng.randrange(2)
        with torch.no_grad():
            return int(self.net(torch.tensor(state, dtype=torch.float32)).argmax())

    def learn(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) < 32:
            return None
        batch = self.rng.sample(list(self.memory), 32)
        s, a, r, ns, d = zip(*batch)
        s, ns = torch.tensor(np.array(s)), torch.tensor(np.array(ns))
        q = self.net(s).gather(1, torch.tensor(a).unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target = torch.tensor(r, dtype=torch.float32) + 0.95 * self.target(ns).max(
                1
            ).values * (1 - torch.tensor(d, dtype=torch.float32))
        loss = nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5)
        self.optimizer.step()
        self.updates += 1
        if self.updates % 100 == 0:
            self.target.load_state_dict(self.net.state_dict())
        return float(loss.detach())
