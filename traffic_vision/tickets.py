from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .analytics import inside_roi


@dataclass
class TicketDetector:
    """Create reviewable violation candidates from calibrated track behaviour.

    These records are evidence candidates, not automatically issued legal fines.
    """

    config: object
    metric_calibration: bool
    issued: set[tuple[int, str, str]] = field(default_factory=set)
    speeding_since: dict[int, float] = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    sequence: int = 0

    def evaluate(self, track, crossings: list[dict], time_s: float, frame: int,
                 confidence: float, box: list[float]) -> list[dict]:
        if not self.config.enabled:
            return []
        events: list[dict] = []
        events.extend(self._speeding(track, time_s, frame, confidence, box))
        events.extend(self._parking(track, time_s, frame, confidence, box))
        events.extend(self._line_violations(track, crossings, time_s, frame, confidence, box))
        return events

    def _speeding(self, track, time_s, frame, confidence, box):
        limit = self.config.speed_limit_kmh
        if limit is None:
            return []
        threshold = float(limit) + self.config.speed_tolerance_kmh
        if track.current_speed_kmh <= threshold:
            self.speeding_since.pop(track.track_id, None)
            return []
        since = self.speeding_since.setdefault(track.track_id, time_s)
        if time_s - since < self.config.speed_min_duration_seconds:
            return []
        if self.metric_calibration:
            kind, status = "speeding", "review_required"
        elif self.config.allow_uncalibrated_speed_review:
            kind, status = "possible_speeding", "calibration_required"
        else:
            return []
        return self._once(
            track, kind, "speed_limit", time_s, frame, confidence, box,
            status=status,
            measured_speed_kmh=round(track.current_speed_kmh, 2),
            limit_kmh=float(limit),
        )

    def _parking(self, track, time_s, frame, confidence, box):
        if track.state != "parked" or track.stationary_since is None or not track.trail:
            return []
        events = []
        point = track.trail[-1]
        if not self.config.no_parking_zones and self.config.review_all_parked:
            dwell = time_s - track.stationary_since
            if dwell >= self.config.parking_grace_seconds:
                events.extend(self._once(
                    track, "parking_review", "global_parking_review",
                    time_s, frame, confidence, box,
                    status="review_required", dwell_seconds=round(dwell, 2),
                ))
        for index, zone in enumerate(self.config.no_parking_zones):
            name = zone.get("name", f"no_parking_{index + 1}")
            points = zone.get("points", [])
            dwell_limit = float(zone.get("max_dwell_seconds", self.config.parking_grace_seconds))
            if points and inside_roi(point, points) and time_s - track.stationary_since >= dwell_limit:
                events.extend(self._once(
                    track, "illegal_parking", name, time_s, frame, confidence, box,
                    dwell_seconds=round(time_s - track.stationary_since, 2),
                    zone=name,
                ))
        return events

    def _line_violations(self, track, crossings, time_s, frame, confidence, box):
        events = []
        rules = {line.get("name"): line for line in self.config.violation_lines}
        for crossing in crossings:
            rule = rules.get(crossing["line"])
            if not rule:
                continue
            allowed = rule.get("allowed_direction")
            if allowed and crossing["direction"] != allowed:
                events.extend(self._once(
                    track, rule.get("type", "wrong_way"), crossing["line"],
                    time_s, frame, confidence, box,
                    observed_direction=crossing["direction"], allowed_direction=allowed,
                ))
        return events

    def _once(self, track, kind, rule, time_s, frame, confidence, box, **details):
        key = (track.track_id, kind, rule)
        if key in self.issued:
            return []
        self.issued.add(key)
        self.sequence += 1
        event = {
            "ticket_id": f"TV-{self.sequence:06d}",
            "status": "review_required",
            "type": kind,
            "rule": rule,
            "track_id": track.track_id,
            "class": track.vehicle_class,
            "frame": frame,
            "time_s": round(time_s, 3),
            "confidence": round(float(confidence), 3),
            "x1": int(box[0]), "y1": int(box[1]),
            "x2": int(box[2]), "y2": int(box[3]),
            "measured_speed_kmh": None, "limit_kmh": None,
            "dwell_seconds": None, "zone": None,
            "observed_direction": None, "allowed_direction": None,
            **details,
        }
        self.counts[kind] += 1
        return [event]
