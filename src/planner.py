"""Observation-only search policy; no case truth is available to this module."""

from __future__ import annotations
import math
import time
import numpy as np
from geometry import bearing_polygon, minimum_enclosing_circle
from coverage import make_cover, optical_cover


class SearchFailure(RuntimeError):
    pass


class Planner:
    def __init__(self, call, mode="omni", policy="adaptive", error_deg=1.005):
        self.call = call
        self.mode, self.policy, self.error_deg = mode, policy, error_deg
        self.position = np.zeros(2)
        self.channel = 1
        self.observations = {c: [] for c in range(1, 21)}
        self.cleared = set()
        self.near = {}
        self.measured = {c: [] for c in range(1, 21)}
        self._estimate_cache = {}
        self.virtual_time = 0.0
        self.actions = []
        self.stats = dict(
            measures=0,
            clear_attempts=0,
            clear_successes=0,
            movement_m=0.0,
            switching_s=0.0,
            fallback_sources=0,
            coverage_stations=0,
            certified_clear_attempts=0,
            certified_clear_failures=0,
        )

    def act(self, path, position=None, channel=None):
        if path != "/enter" and time.perf_counter() > self.deadline:
            raise SearchFailure(
                "Real-time safety reserve reached; completeness not certified."
            )
        p = None if position is None else np.asarray(position, float)
        kwargs = {} if p is None else {"position": p.tolist(), "channel": int(channel)}
        r = self.call(path, **kwargs)
        if r.get("accepted") is not True:
            raise SearchFailure(f"Action was not accepted: {path}: {r}")
        if p is not None:
            self.stats["movement_m"] += float(np.linalg.norm(p - self.position))
            self.position = p.copy()
        if path == "/measure":
            self.stats["measures"] += 1
            self.measured[channel].append(p.copy())
            self.stats["switching_s"] += int(channel != self.channel)
            self.channel = channel
            if r["measure_result"] == "direction":
                self.observations[channel].append((*p.tolist(), float(r["svd_deg"])))
            elif r["measure_result"] == "near":
                self.near[channel] = p.copy()
        if path == "/clear":
            self.stats["clear_attempts"] += 1
            if r["clear_result"] == "success":
                self.cleared.add(channel)
                self.stats["clear_successes"] += 1
        self.virtual_time = float(r["virtual_time_s"])
        self.actions.append(
            {
                "path": path,
                "position": None if p is None else p.tolist(),
                "channel": channel,
                "response": r,
            }
        )
        if self.virtual_time > 350000:
            raise SearchFailure("Virtual-time safety reserve reached.")
        return r

    def polygon(self, channel):
        return bearing_polygon(
            self.observations[channel],
            error_deg=self.error_deg,
            max_range=1500,
            circle_sides=180,
        )

    def estimate(self, channel):
        key = (channel, len(self.observations[channel]))
        if key in self._estimate_cache:
            return self._estimate_cache[key]
        p = self.polygon(channel)
        if not len(p):
            raise SearchFailure(
                "Inconsistent positive bearings: check coordinates/error bound."
            )
        c, r = minimum_enclosing_circle(p)
        self._estimate_cache[key] = (p, c, r)
        return p, c, r

    def try_clear(self, channel, center, certified=False):
        if certified:
            self.stats["certified_clear_attempts"] += 1
        r = self.act("/clear", center, channel)
        success = r["clear_result"] == "success"
        if certified and not success:
            self.stats["certified_clear_failures"] += 1
            raise SearchFailure(
                "A geometrically guaranteed clear failed: model/protocol mismatch."
            )
        return success

    def second_point(self, channel, poly, side=1):
        """Reception-safe candidate filtering for omnidirectional targets."""
        obs = self.observations[channel]
        origin = np.array(obs[0][:2])
        theta = math.radians(obs[0][2])
        e = np.array([math.cos(theta), math.sin(theta)])
        n = np.array([-e[1], e[0]])
        proj = (poly - origin) @ e
        lo, hi = float(proj.min()), float(proj.max())
        mid = 0.5 * (lo + hi)
        candidates = []
        samples = np.vstack([poly, (poly + np.roll(poly, -1, axis=0)) / 2])
        for along in [mid, 0.35 * lo + 0.65 * hi, 0.65 * lo + 0.35 * hi]:
            for lateral in (
                [60.0, 100.0, 180.0, 260.0, 360.0]
                if self.policy == "route"
                else [180.0, 300.0, 450.0, 600.0, 680.0]
            ):
                for sign in [side, -side]:
                    q = origin + along * e + sign * lateral * n
                    if (
                        self.mode == "omni"
                        and np.max(np.linalg.norm(poly - q, axis=1)) > 999.9
                    ):
                        continue
                    if any(
                        np.linalg.norm(q - old) < 2 for old in self.measured[channel]
                    ):
                        continue
                    v = samples - origin
                    w = samples - q
                    denom = np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1)
                    valid = denom > 1e-6
                    sine = (
                        np.abs(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0])[valid]
                        / denom[valid]
                    )
                    score = float(sine.min()) / (
                        1 + np.linalg.norm(q - self.position) / 900
                    )
                    if self.policy == "route":
                        # Minimise estimated approach + information acquisition + service travel.
                        score = 1 / (
                            30
                            + np.linalg.norm(q - self.position)
                            + np.mean(np.linalg.norm(samples - q, axis=1))
                            + 100 / max(0.05, float(sine.min()))
                        )
                    if sign != side:
                        score *= 0.999
                    candidates.append((score, q))
        if not candidates:
            center, _ = minimum_enclosing_circle(poly)
            return center
        return max(candidates, key=lambda z: z[0])[1]

    def localize(self, channel):
        if channel in self.cleared:
            return
        if channel in self.near:
            self.try_clear(channel, self.near[channel], certified=True)
            return
        first = self.observations[channel][0]
        failed_points = []
        for step in range(8):
            poly, center, radius = self.estimate(channel)
            if radius <= 19.5:
                self.try_clear(channel, center, certified=True)
                return
            # A cheap optical attempt is an optimisation, never a stopping proof.
            if radius <= 65 and not any(
                np.linalg.norm(center - p) < 2 for p in failed_points
            ):
                if self.try_clear(channel, center):
                    return
                failed_points.append(center.copy())
            if len(self.observations[channel]) == 1:
                q = self.second_point(channel, poly, side=1 if step % 2 == 0 else -1)
                # If the reflected first candidate has already failed, try closer offsets.
                if any(np.linalg.norm(q - p) < 1 for p in failed_points):
                    origin = np.array(first[:2])
                    ang = math.radians(first[2])
                    e = np.array([math.cos(ang), math.sin(ang)])
                    n = np.array([-e[1], e[0]])
                    q = (
                        origin
                        + (0.25 + 0.1 * (step // 2)) * ((center - origin) @ e) * e
                        + ((-1) ** step) * 120 * n
                    )
            else:
                q = center.copy()
                if any(
                    np.linalg.norm(q - np.array(o[:2])) < 2
                    for o in self.observations[channel]
                ) or any(np.linalg.norm(q - p) < 2 for p in failed_points):
                    ang = math.radians(first[2])
                    n = np.array([-math.sin(ang), math.cos(ang)])
                    q = (
                        center
                        + ((-1) ** step) * max(25.0, min(100.0, radius * 0.6)) * n
                    )
            if any(np.linalg.norm(q - old) < 2 for old in self.measured[channel]):
                theta = math.radians(first[2])
                e = np.array([math.cos(theta), math.sin(theta)])
                n = np.array([-e[1], e[0]])
                options = [
                    center + a * e + b * n
                    for a, b in [
                        (0, 40),
                        (0, -40),
                        (40, 0),
                        (-40, 0),
                        (0, 80),
                        (0, -80),
                        (80, 80),
                        (-80, -80),
                    ]
                ]
                options = [
                    v
                    for v in options
                    if all(
                        np.linalg.norm(v - old) >= 2 for old in self.measured[channel]
                    )
                ]
                if not options:
                    break
                q = min(options, key=lambda v: np.linalg.norm(v - self.position))
            r = self.act("/measure", q, channel)
            if r["measure_result"] == "near":
                self.try_clear(channel, q, certified=True)
                return
            if r["measure_result"] == "no_signal":
                failed_points.append(q.copy())
        # Finite optical cover is valid for every source orientation and error field.
        self.stats["fallback_sources"] += 1
        poly, _, _ = self.estimate(channel)
        points = optical_cover(poly, spacing=26.0, angle=first[2])
        # Nearest first, then short steps. Points cover entire feasible polygon.
        remaining = list(points)
        while remaining:
            i = min(
                range(len(remaining)),
                key=lambda i: np.linalg.norm(remaining[i] - self.position),
            )
            if self.try_clear(channel, remaining.pop(i)):
                return
        raise SearchFailure(
            "Optical cover exhausted without clearing a detected source."
        )

    def order_sites(self, sites):
        """Open nearest-neighbour tour followed by improving 2-opt reversals."""
        remaining = list(sites)
        route = []
        here = self.position
        while remaining:
            j = min(
                range(len(remaining)), key=lambda j: np.linalg.norm(remaining[j] - here)
            )
            here = remaining.pop(j)
            route.append(here)

        def cost(r):
            a = np.vstack([self.position, r])
            return float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum())

        best = cost(route)
        for _ in range(4):
            changed = False
            for i in range(len(route) - 1):
                for j in range(i + 1, len(route)):
                    cand = route[:i] + list(reversed(route[i : j + 1])) + route[j + 1 :]
                    value = cost(cand)
                    if value < best - 1e-7:
                        route, best = cand, value
                        changed = True
            if not changed:
                break
        return route

    def run(self):
        self.start = time.perf_counter()
        self.deadline = self.start + 1200
        r = self.act("/enter")
        remaining = float(r.get("remaining_real_duration_s", 1200))
        self.deadline = self.start + max(0.0, remaining - 8.0)
        sites = [np.array(p, float) for p in make_cover(self.mode)]
        # The origin is free to visit and supplies useful early bearings.
        if not any(np.linalg.norm(p) < 1e-8 for p in sites):
            sites.insert(0, np.zeros(2))
        scanned = []
        while sites:
            if self.policy == "route":
                sites = self.order_sites(sites)
            i = (
                0
                if self.policy == "route"
                else min(
                    range(len(sites)),
                    key=lambda i: np.linalg.norm(sites[i] - self.position),
                )
            )
            station = sites.pop(i)
            self.stats["coverage_stations"] += 1
            channels = [c for c in range(1, 21) if c not in self.cleared]
            channels.sort(key=lambda c: (c != self.channel, c))
            for c in channels:
                r = self.act("/measure", station, c)
                if r["measure_result"] == "near":
                    self.try_clear(c, station, certified=True)
            scanned.append(station)
            if self.policy in ("adaptive", "route"):
                pending = [
                    c
                    for c in range(1, 21)
                    if c not in self.cleared and self.observations[c]
                ]
                while pending:
                    estimates = {c: self.estimate(c) for c in pending}
                    # Serve nearby sources immediately; distant ones can acquire more bearings.
                    if self.policy == "route" and sites:
                        next_station = self.order_sites(sites)[0]
                        direct = np.linalg.norm(next_station - self.position)
                        costs = {
                            c: np.linalg.norm(estimates[c][1] - self.position)
                            + np.linalg.norm(next_station - estimates[c][1])
                            - direct
                            for c in pending
                        }
                        chosen = min(
                            pending, key=lambda c: costs[c] + 0.1 * estimates[c][2]
                        )
                        # An unresolved long strip is better measured from the next scheduled station.
                        if costs[chosen] > 250 or (
                            len(self.observations[chosen]) < 2
                            and estimates[chosen][2] > 100
                        ):
                            break
                    else:
                        chosen = min(
                            pending,
                            key=lambda c: np.linalg.norm(
                                estimates[c][1] - self.position
                            ),
                        )
                        distance = np.linalg.norm(estimates[chosen][1] - self.position)
                        if distance > 900 and sites:
                            break
                    self.localize(chosen)
                    pending.remove(chosen)
            if len(self.cleared) == 16:
                sites = []
                break
        pending = [
            c for c in range(1, 21) if c not in self.cleared and self.observations[c]
        ]
        while pending:
            chosen = min(
                pending,
                key=lambda c: np.linalg.norm(self.estimate(c)[1] - self.position),
            )
            self.localize(chosen)
            pending.remove(chosen)
        certificate = (
            "known_upper_bound_16"
            if len(self.cleared) == 16
            else "complete_directional_cover"
            if self.mode == "mixed"
            else "complete_distance_cover"
        )
        self.act("/exit")
        wall = time.perf_counter() - self.start
        return {
            **self.stats,
            "mode": self.mode,
            "policy": self.policy,
            "cleared": len(self.cleared),
            "cleared_channels": sorted(self.cleared),
            "virtual_time_s": self.virtual_time,
            "average_time_s": self.virtual_time / max(1, len(self.cleared)),
            "program_time_s": wall,
            "completion_certificate": certificate,
            "error_deg": self.error_deg,
        }
