from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median


@dataclass
class Observation:
    frame: int
    time_s: float
    center: tuple[float, float]
    speed_kmh: float = 0.0


@dataclass
class VehicleTrack:
    track_id: int
    vehicle_class: str
    first_frame: int
    first_time_s: float
    last_frame: int
    last_time_s: float
    state: str = "unknown"
    distance_m: float = 0.0
    max_speed_kmh: float = 0.0
    current_speed_kmh: float = 0.0
    speed_sum: float = 0.0
    speed_samples: int = 0
    observations: deque = field(default_factory=deque)
    trail: deque = field(default_factory=deque)
    stationary_since: float | None = None
    line_sides: dict[str, float] = field(default_factory=dict)
    crossings: list[dict] = field(default_factory=list)

    @property
    def average_speed_kmh(self) -> float:
        return self.speed_sum / self.speed_samples if self.speed_samples else 0.0

    def update(self, frame, time_s, center, calibration, config) -> float:
        previous = self.observations[-1] if self.observations else None
        self.last_frame, self.last_time_s = frame, time_s
        if previous:
            distance = calibration.distance_m(previous.center, center)
            elapsed = time_s - previous.time_s
            self.distance_m += distance
            instant_speed = distance / elapsed * 3.6 if elapsed > 0 else 0.0
            self.speed_sum += instant_speed
            self.speed_samples += 1
        else:
            instant_speed = 0.0
        self.observations.append(Observation(frame, time_s, center, instant_speed))
        self.trail.append((int(center[0]), int(center[1])))
        while self.observations and time_s - self.observations[0].time_s > config.speed_window_seconds:
            self.observations.popleft()
        while len(self.trail) > config.trail_length:
            self.trail.popleft()

        if len(self.observations) >= 2:
            oldest = self.observations[0]
            dt = time_s - oldest.time_s
            window_speed = calibration.distance_m(oldest.center, center) / dt * 3.6 if dt else 0.0
        else:
            window_speed = 0.0
        # The first observation has no preceding interval, so its synthetic
        # zero must not pull down the rolling speed estimate.
        valid_speeds = [o.speed_kmh for o in self.observations if o.frame != self.first_frame]
        self.current_speed_kmh = median(valid_speeds) if valid_speeds else 0.0
        self.max_speed_kmh = max(self.max_speed_kmh, window_speed)
        age = time_s - self.first_time_s
        if age < config.warmup_seconds:
            self.state = "unknown"
        elif self.current_speed_kmh >= config.moving_threshold_kmh:
            self.state, self.stationary_since = "moving", None
        elif self.current_speed_kmh <= config.parked_threshold_kmh:
            if self.stationary_since is None:
                self.stationary_since = time_s
            dwell = time_s - self.stationary_since
            self.state = "parked" if dwell >= config.stationary_seconds else "stopped"
        else:
            self.state = "stopped"
        return self.current_speed_kmh

    def summary(self) -> dict:
        return {
            "track_id": self.track_id,
            "class": self.vehicle_class,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "entry_time_s": round(self.first_time_s, 3),
            "exit_time_s": round(self.last_time_s, 3),
            "duration_s": round(self.last_time_s - self.first_time_s, 3),
            "distance_m": round(self.distance_m, 2),
            "average_speed_kmh": round(self.average_speed_kmh, 2),
            "max_speed_kmh": round(self.max_speed_kmh, 2),
            "final_state": self.state,
            "line_crossings": len(self.crossings),
        }
