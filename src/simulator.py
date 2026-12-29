"""Independent local simulator; never reads official cases or credentials.

The distributions used here are experiment assumptions, not claims about the
official simulator.  A planner should receive only ``sim.call``; ``truth`` is
reserved for the experiment evaluator after the run.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path


class LocalSimulator:
    def __init__(
        self,
        seed,
        mode="omni",
        n_sources=None,
        error_mode="smooth",
        *,
        log_path=None,
        remaining_real_duration_s=1200,
        sources=None,
    ):
        if mode not in ("omni", "mixed"):
            raise ValueError("mode must be omni or mixed")
        if error_mode not in ("smooth", "hash", "zero", "plus", "minus"):
            raise ValueError("unknown error_mode")
        rng = random.Random(seed)
        self._seed = seed
        self._error_mode = error_mode
        self._sources = []
        if sources is None:
            n_sources = rng.randint(10, 16) if n_sources is None else n_sources
            if not isinstance(n_sources, int) or not 0 <= n_sources <= 20:
                raise ValueError("n_sources must be an integer in 0..20")
            for channel in rng.sample(range(1, 21), n_sources):
                radius = 1800 * math.sqrt(rng.random())
                angle = rng.uniform(0, 2 * math.pi)
                self._sources.append(
                    dict(
                        channel=channel,
                        x=radius * math.cos(angle),
                        y=radius * math.sin(angle),
                        radius=rng.uniform(1000, 1500),
                        orientation_deg=(
                            rng.uniform(0, 360)
                            if mode == "mixed" and rng.random() < 0.5
                            else None
                        ),
                        cleared=False,
                    )
                )
        else:
            self._sources = copy.deepcopy(sources)
            for source in self._sources:
                source.setdefault("cleared", False)
                source.setdefault("orientation_deg", None)
                source.setdefault("radius", 1000.0)
        self._phases = {
            s["channel"]: tuple(rng.uniform(0, 2 * math.pi) for _ in range(3))
            for s in self._sources
        }
        self._position = (0.0, 0.0)
        self._channel = 1
        self._time_us = 0
        self._entered = False
        self._closed = False
        self._started = None
        self._remaining_s = min(1200, max(0, int(remaining_real_duration_s)))
        self._log_path = Path(log_path) if log_path else None
        self._actions = []
        self._counts = {
            "measure": 0,
            "clear": 0,
            "successful_clear": 0,
            "channel_switch": 0,
            "distance_m": 0.0,
        }

    def _response(self, accepted=True, **fields):
        return dict(
            accepted=accepted,
            real_timestamp_ms=int(time.time() * 1000),
            virtual_time_s=self._time_us / 1_000_000 if accepted else 0,
            **fields,
        )

    def _error(self, source, x, y):
        if self._error_mode == "zero":
            return 0.0
        if self._error_mode == "plus":
            return 1.0
        if self._error_mode == "minus":
            return -1.0
        if self._error_mode == "hash":
            key = f"{self._seed}|{source['channel']}|{float(x).hex()}|{float(y).hex()}"
            value = int.from_bytes(
                hashlib.blake2b(key.encode(), digest_size=8).digest(), "big"
            )
            return 2 * value / (2**64 - 1) - 1
        a, b, c = self._phases[source["channel"]]
        return (
            0.5 * math.sin(x / 173 + y / 269 + a)
            + 0.3 * math.sin(x / 61 - y / 113 + b)
            + 0.2 * math.sin(x / 431 + y / 47 + c)
        )

    @staticmethod
    def _in_coverage(source, position):
        dx, dy = position[0] - source["x"], position[1] - source["y"]
        if math.hypot(dx, dy) > source["radius"] + 1e-10:
            return False
        orientation = source.get("orientation_deg")
        if orientation is None:
            return True
        angle = math.radians(orientation)
        return dx * math.cos(angle) + dy * math.sin(angle) >= -1e-10

    def call(self, path, position=None, channel=None):
        if path not in ("/enter", "/measure", "/clear", "/exit"):
            raise ValueError("unknown path")
        if self._closed:
            raise ConnectionError("local test has ended; interface is closed")
        if (
            self._started is not None
            and time.monotonic() - self._started >= self._remaining_s
        ):
            self._closed = True
            raise ConnectionError("local real-time deadline reached")
        if path in ("/measure", "/clear"):
            if isinstance(position, dict):
                if set(position) != {"x", "y"}:
                    raise ValueError("position must contain only x and y")
                position = (position["x"], position["y"])
            if position is None or len(position) != 2:
                raise ValueError("position must have two coordinates")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or abs(v) > 2_000_000
                for v in position
            ):
                raise ValueError("invalid coordinate")
            if (
                isinstance(channel, bool)
                or not isinstance(channel, int)
                or not 1 <= channel <= 20
            ):
                raise ValueError("channel must be an integer in 1..20")
            position = tuple(float(v) for v in position)
        elif position is not None or channel is not None:
            raise ValueError("enter and exit do not accept position or channel")
        if path == "/enter":
            if self._entered:
                return self._record(path, position, channel, self._response(False))
            self._entered = True
            self._started = time.monotonic()
            response = self._response(
                max_virtual_duration_s=360000,
                max_real_duration_s=1200,
                remaining_real_duration_s=self._remaining_s,
            )
        elif not self._entered:
            response = self._response(False)
        elif path == "/exit":
            self._closed = True
            response = self._response(exit_reason="user_exit")
        else:
            distance = math.dist(self._position, position)
            self._counts["distance_m"] += distance
            self._position = position
            source = next(
                (
                    s
                    for s in self._sources
                    if s["channel"] == channel and not s["cleared"]
                ),
                None,
            )
            travel_us = round(distance / 5 * 1_000_000)
            if path == "/measure":
                switched = int(channel != self._channel)
                self._time_us += travel_us + (5 + switched) * 1_000_000
                self._channel = channel
                self._counts["measure"] += 1
                self._counts["channel_switch"] += switched
                if source is None or not self._in_coverage(source, position):
                    response = self._response(measure_result="no_signal")
                elif math.dist(position, (source["x"], source["y"])) <= 5:
                    response = self._response(measure_result="near")
                else:
                    bearing = math.degrees(
                        math.atan2(source["y"] - position[1], source["x"] - position[0])
                    )
                    reported = (
                        round((bearing + self._error(source, *position)) % 360, 2) % 360
                    )
                    response = self._response(
                        measure_result="direction", svd_deg=reported
                    )
            else:
                success = (
                    source is not None
                    and math.dist(position, (source["x"], source["y"])) <= 20
                )
                self._time_us += travel_us + (3 + 2 * success) * 1_000_000
                self._counts["clear"] += 1
                self._counts["successful_clear"] += int(success)
                if success:
                    source["cleared"] = True
                response = self._response(
                    clear_result="success" if success else "no_target_in_range"
                )
            if self._time_us >= 360000 * 1_000_000:
                self._closed = True
        return self._record(path, position, channel, response)

    def _record(self, path, position, channel, response):
        record = dict(
            path=path,
            position=position,
            channel=channel,
            response=copy.deepcopy(response),
        )
        self._actions.append(record)
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return response

    def truth(self):
        """Evaluation only. The planning module must never call this method."""
        return copy.deepcopy(
            dict(
                sources=self._sources,
                n_sources=len(self._sources),
                n_cleared=sum(s["cleared"] for s in self._sources),
                virtual_time_s=self._time_us / 1_000_000,
                counts=self._counts,
                actions=self._actions,
            )
        )
