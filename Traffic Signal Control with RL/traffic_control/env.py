"""Small dependency-light traffic simulator with a Gym-like interface.

This intentionally models four approach queues rather than vehicle physics. It is
fast enough for repeatable controller comparisons; SUMO can later replace it.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class EnvConfig:
    horizon: int = 900
    min_green: int = 10
    max_green: int = 45
    yellow: int = 3
    queue_capacity: int = 40
    service_rate: int = 1
    arrival_rates: tuple[float, float, float, float] = (0.20, 0.20, 0.20, 0.20)


class TrafficEnv:
    """Two-phase intersection, with safe yellow clearance on every switch.

    Actions: 0 = north/south green, 1 = east/west green. A requested phase
    change enters yellow; the new phase becomes active after the clearance.
    Observations are normalized queue lengths, waiting ages, phase, and green age.
    """
    observation_size = 11
    action_size = 2

    def __init__(self, config: EnvConfig | None = None, seed: int | None = None):
        self.config = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.queues = np.zeros(4, dtype=np.int32)  # N,S,E,W
        self.waiting = np.zeros(4, dtype=np.float32)  # aggregate vehicle-wait seconds
        self.phase = 0
        self.requested_phase = 0
        self.green_age = 0
        self.yellow_left = 0
        self.step_count = 0
        self.completed = 0
        self.total_arrived = 0
        self.total_wait = 0.0
        self.stops = 0
        return self._obs(), {"queues": self.queues.copy()}

    def _obs(self):
        c = self.config
        q = self.queues.astype(np.float32) / c.queue_capacity
        w = np.clip(self.waiting / max(1, c.queue_capacity * 60), 0, 1)
        phase = np.array([float(self.phase == 0), float(self.phase == 1)], dtype=np.float32)
        age = np.array([self.green_age / c.max_green], dtype=np.float32)
        return np.concatenate((q, w, phase, age)).astype(np.float32)

    def step(self, action: int):
        c = self.config
        action = int(action)
        if action not in (0, 1):
            raise ValueError("action must be 0 (N/S) or 1 (E/W)")

        # A switch is only initiated after minimum green, and never mid-yellow.
        can_switch = self.yellow_left == 0 and self.green_age >= c.min_green
        if can_switch and (action != self.phase or self.green_age >= c.max_green):
            target = action if self.green_age < c.max_green else 1 - self.phase
            self.requested_phase = target
            self.yellow_left = c.yellow
            self.green_age = 0

        # Demand is independent per approach; protect against unbounded queues.
        arrivals = self.rng.poisson(np.asarray(c.arrival_rates, dtype=float)).astype(np.int32)
        self.total_arrived += int(arrivals.sum())
        self.queues += arrivals
        overflow = np.maximum(self.queues - c.queue_capacity, 0)
        self.queues = np.minimum(self.queues, c.queue_capacity)

        served = np.zeros(4, dtype=np.int32)
        if self.yellow_left > 0:
            self.yellow_left -= 1
            if self.yellow_left == 0:
                self.phase = self.requested_phase
        else:
            lanes = (0, 1) if self.phase == 0 else (2, 3)
            for i in lanes:
                served[i] = min(self.queues[i], c.service_rate)
            self.queues -= served
            self.completed += int(served.sum())
            self.green_age += 1

        self.stops += int(np.count_nonzero((arrivals > 0) & (self.queues > 0)))
        self.waiting += self.queues
        self.total_wait += float(self.queues.sum())
        self.step_count += 1
        # Queue, accumulated waiting, blocked overflow and switching are all
        # visible to the learner. Scale waiting to keep reward well-conditioned.
        reward = -float(self.queues.sum()) - 0.01 * float(self.waiting.sum())
        reward -= 2.0 * float(overflow.sum())
        if self.yellow_left == c.yellow:
            reward -= 2.0
        terminated = self.step_count >= c.horizon
        info = self.metrics()
        return self._obs(), reward, terminated, False, info

    def metrics(self):
        return {
            "step": self.step_count,
            "queue_total": int(self.queues.sum()),
            "avg_queue": float(self.queues.mean()),
            "avg_wait": self.total_wait / max(1, self.total_arrived),
            "throughput": self.completed,
            "unfinished": int(self.queues.sum()),
            "stops": self.stops,
        }
