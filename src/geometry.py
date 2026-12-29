"""Conservative bearing geometry for CUMCM 2026 B.

Coordinates are metres; bearings are degrees counterclockwise from +x.
An observation is ``(station_x, station_y, reported_bearing_deg)``.
Positive bearing observations are sufficient for these convex operations.
Negative reception observations generally create nonconvex feasible sets.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def _points(points: Iterable) -> np.ndarray:
    a = np.asarray(points, dtype=float)
    if a.size == 0:
        return np.empty((0, 2), dtype=float)
    a = a.reshape((-1, 2))
    if not np.isfinite(a).all():
        raise ValueError("Coordinates must be finite.")
    return a


def clip_halfplane(poly, normal, offset: float, tol: float = 1e-9) -> np.ndarray:
    """Clip an ordered convex polygon to ``normal @ x <= offset``.

    A tolerance-expanded halfplane is used, so roundoff does not deliberately
    cut off feasible boundary points. Empty output has shape (0, 2).
    """
    p = _points(poly)
    n = np.asarray(normal, dtype=float).reshape(2)
    scale = float(np.linalg.norm(n))
    if scale == 0:
        return p.copy() if offset >= 0 else np.empty((0, 2))
    if len(p) == 0:
        return p.copy()
    n = n / scale
    b = float(offset) / scale + float(tol)
    d = p @ n - b
    if np.all(d <= 0):
        return p.copy()
    if np.all(d > 0):
        return np.empty((0, 2))
    out = []
    prev, dp = p[-1], d[-1]
    for curr, dc in zip(p, d):
        prev_in, curr_in = dp <= 0, dc <= 0
        if prev_in != curr_in:
            t = dp / (dp - dc)
            out.append(prev + t * (curr - prev))
        if curr_in:
            out.append(curr)
        prev, dp = curr, dc
    result = np.asarray(out, dtype=float).reshape((-1, 2))
    if len(result) > 1:
        keep = np.linalg.norm(result - np.roll(result, 1, axis=0), axis=1) > 1e-11
        if np.any(keep):
            result = result[keep]
        else:
            result = result[:1]
    return result


def disk_polygon(center=(0.0, 0.0), radius=1800.0, sides=720, outer=True) -> np.ndarray:
    """Return a regular circumscribed (outer) or inscribed disk polygon."""
    if radius < 0 or sides < 3:
        raise ValueError("radius must be nonnegative and sides at least three")
    center = np.asarray(center, dtype=float).reshape(2)
    if radius == 0:
        return center[None, :].copy()
    angles = (2 * np.arange(int(sides)) + 1) * math.pi / int(sides)
    vertex_radius = radius / math.cos(math.pi / sides) if outer else radius
    return center + vertex_radius * np.column_stack((np.cos(angles), np.sin(angles)))


def clip_disk(poly, center, radius, sides=720, outer=True) -> np.ndarray:
    """Intersect with a polygonal disk; ``outer=True`` preserves feasibility.

    An outer disk has radial excess at most radius*(sec(pi/sides)-1).
    An inner disk gives conservative *guaranteed reception* constraints.
    """
    p = _points(poly)
    if radius < 0 or sides < 3:
        raise ValueError("radius must be nonnegative and sides at least three")
    center = np.asarray(center, dtype=float).reshape(2)
    apothem = float(radius) if outer else float(radius) * math.cos(math.pi / sides)
    # Inner constraints use zero outward tolerance: retained q must stay inside.
    tol = 1e-9 if outer else 0.0
    for angle in 2 * math.pi * np.arange(int(sides)) / int(sides):
        normal = np.array([math.cos(angle), math.sin(angle)])
        p = clip_halfplane(p, normal, float(normal @ center + apothem), tol=tol)
        if not len(p):
            break
    return p


def bearing_polygon(
    observations, bound=1800, error_deg=1.005, *, max_range=None, circle_sides=720
) -> np.ndarray:
    """Conservative feasible polygon for positive bearing observations.

    By default, impose the origin-centred target disk and bearing wedges only.
    Supply ``max_range=1500`` when the observation is a positive reception with
    the stated unknown reception radius in [1000, 1500]. All circular bounds
    are circumscribed, hence the returned polygon contains the exact region.
    """
    if not 0 <= error_deg < 90:
        raise ValueError("error_deg must lie in [0, 90)")
    p = disk_polygon(radius=float(bound), sides=circle_sides, outer=True)
    for ox, oy, theta in observations:
        station = np.array([ox, oy], dtype=float)
        low, high = np.deg2rad([theta - error_deg, theta + error_deg])
        # cross(u_low, x-station) >= 0; cross(u_high, x-station) <= 0.
        normals = (
            np.array([math.sin(low), -math.cos(low)]),
            np.array([-math.sin(high), math.cos(high)]),
        )
        for normal in normals:
            p = clip_halfplane(p, normal, float(normal @ station))
        if max_range is not None and len(p):
            p = clip_disk(p, station, float(max_range), circle_sides, outer=True)
        if not len(p):
            break
    return p


def farthest_pair(poly):
    """Return two farthest vertices and their distance (O(n^2), bounded RAM)."""
    p = _points(poly)
    if len(p) == 0:
        return np.full(2, np.nan), np.full(2, np.nan), 0.0
    best, best_i, best_j = -1.0, 0, 0
    for start in range(0, len(p), 256):
        delta = p[start : start + 256, None, :] - p[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", delta, delta)
        i, j = np.unravel_index(int(np.argmax(d2)), d2.shape)
        if d2[i, j] > best:
            best, best_i, best_j = float(d2[i, j]), start + i, j
    return p[best_i].copy(), p[best_j].copy(), math.sqrt(max(0.0, best))


def polygon_diameter(poly) -> float:
    """Diameter of a convex polygon equals its greatest vertex-pair distance."""
    return farthest_pair(poly)[2]


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _contains(circle, point):
    c, r = circle
    return float(np.linalg.norm(point - c)) <= r + 1e-10 * max(1.0, r)


def _diameter_circle(a, b):
    c = (a + b) / 2.0
    return c, max(float(np.linalg.norm(a - c)), float(np.linalg.norm(b - c)))


def _circumcircle(a, b, c):
    # Translate first, which is more stable than squaring absolute coordinates.
    u, v = b - a, c - a
    det = 2.0 * _cross(u, v)
    if abs(det) <= 1e-14 * max(1.0, float(np.linalg.norm(u) * np.linalg.norm(v))):
        return None
    u2, v2 = float(u @ u), float(v @ v)
    center = a + np.array(
        [(u2 * v[1] - v2 * u[1]) / det, (u[0] * v2 - v[0] * u2) / det]
    )
    radius = max(float(np.linalg.norm(center - x)) for x in (a, b, c))
    return center, radius


def _circle_two_boundary(points, a, b):
    diameter = _diameter_circle(a, b)
    left = right = None
    ab = b - a
    for point in points:
        if _contains(diameter, point):
            continue
        side = _cross(ab, point - a)
        circle = _circumcircle(a, b, point)
        if circle is None:
            continue
        side_center = _cross(ab, circle[0] - a)
        if side > 0 and (left is None or side_center > _cross(ab, left[0] - a)):
            left = circle
        elif side < 0 and (right is None or side_center < _cross(ab, right[0] - a)):
            right = circle
    if left is None and right is None:
        return diameter
    if left is None:
        return right
    if right is None:
        return left
    return left if left[1] <= right[1] else right


def _circle_one_boundary(points, a):
    circle = (a.copy(), 0.0)
    for i, b in enumerate(points):
        if not _contains(circle, b):
            circle = (
                _diameter_circle(a, b)
                if circle[1] == 0.0
                else _circle_two_boundary(points[: i + 1], a, b)
            )
    return circle


def minimum_enclosing_circle(poly):
    """Smallest covering circle of the vertices, hence of their convex hull.

    Randomized incremental construction, using a fixed seed for reproducibility.
    Empty input returns (NaN centre, NaN radius) so inconsistent observations
    cannot accidentally satisfy a localisation stopping criterion.
    """
    p = _points(poly)
    if not len(p):
        return np.full(2, np.nan), float("nan")
    p = p[np.random.default_rng(20260910).permutation(len(p))]
    circle = None
    for i, point in enumerate(p):
        if circle is None or not _contains(circle, point):
            circle = _circle_one_boundary(p[: i + 1], point)
    center, radius = circle
    # Floating point coverage safeguard; no arbitrary metre-scale inflation.
    radius = max(radius, float(np.linalg.norm(p - center, axis=1).max()))
    return center.copy(), radius


def guaranteed_second_region(source_poly, bound=None, min_range=1000, circle_sides=180):
    """Inner polygon of second stations guaranteed to receive every candidate.

    For convex source_poly, max_x ||q-x|| is attained at a vertex. Intersect
    radius-min_range disks centred on every vertex. Inscribed disks make the
    returned station set conservative. An optional bound restricts stations
    to the origin-centred disk; the problem does NOT require that restriction.
    """
    sources = _points(source_poly)
    if not len(sources):
        return np.empty((0, 2))
    stations = disk_polygon(sources[0], min_range, circle_sides, outer=False)
    if bound is not None:
        stations = clip_disk(stations, [0, 0], bound, circle_sides, outer=False)
    for source in sources:
        stations = clip_disk(stations, source, min_range, circle_sides, outer=False)
        if not len(stations):
            break
    return stations


def crossing_angle_lower_bound(
    source_poly, first_point, second_point, first_bearing_deg, error_deg=1.005
):
    """Certified lower bound (degrees) on the acute crossing angle.

    Requires source_poly to lie in the first observation's bearing wedge.
    The formula bounds |sin(crossing)| uniformly over that full wedge and
    uses the exact maximum second-station distance over polygon vertices.
    A station coinciding with a possible source is conservatively scored zero.
    """
    sources = _points(source_poly)
    if not len(sources):
        return 0.0
    first = np.asarray(first_point, dtype=float).reshape(2)
    second = np.asarray(second_point, dtype=float).reshape(2)
    baseline = second - first
    length = float(np.linalg.norm(baseline))
    max_distance = float(np.linalg.norm(sources - second, axis=1).max())
    if length == 0 or max_distance == 0:
        return 0.0
    baseline_angle = math.atan2(baseline[1], baseline[0])
    difference = abs(
        (math.radians(first_bearing_deg) - baseline_angle + math.pi) % (2 * math.pi)
        - math.pi
    )
    acute_difference = min(difference, math.pi - difference)
    min_sine = math.sin(max(0.0, acute_difference - math.radians(error_deg)))
    lower_sine = min(1.0, length * min_sine / max_distance)
    return math.degrees(math.asin(lower_sine))
