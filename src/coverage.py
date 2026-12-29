"""Certified finite search covers for CUMCM 2026 B, questions 3 and 4.

Only NumPy and the Python standard library are used.  Coordinates and distances
are in metres, and public angle arguments are in degrees.  Numerical evidence
supports the geometric proofs in notes/coverage.md; it is not a substitute for
those proofs.  Detection locations outside the source disk are intentional.
"""

from functools import lru_cache
import math
import numpy as np


def _segment_distance_to_origin(p, q):
    d = q - p
    norm2 = float(d @ d)
    t = 0.0 if norm2 == 0 else float(np.clip(-(p @ d) / norm2, 0, 1))
    return float(np.linalg.norm(p + t * d))


def _convex_distance_to_origin(poly):
    """Distance from zero to a closed convex polygon, in either orientation."""
    nxt = np.roll(poly, -1, axis=0)
    cross = poly[:, 0] * nxt[:, 1] - poly[:, 1] * nxt[:, 0]
    if np.all(cross >= -1e-9) or np.all(cross <= 1e-9):
        return 0.0
    return min(_segment_distance_to_origin(p, q) for p, q in zip(poly, nxt))


def _mode(mode):
    name = str(mode).lower()
    if name in {"3", "q3", "omni", "omnidirectional"}:
        return 3
    if name in {"4", "q4", "directional", "semicircle", "mixed"}:
        return 4
    raise ValueError("mode must be q3/omni/3 or q4/directional/4")


@lru_cache(maxsize=2)
def _certificate(mode):
    region_radius = 1800.0
    if mode == 3:
        # Explicit seven-point construction.  Enumerating all closed Voronoi
        # cells would also retain six outer cells tangent to the source disk.
        ring_radius = region_radius * math.cos(math.pi / 6)
        ring_height = 3 * region_radius / 4
        points = np.array(
            [
                [-ring_radius / 2, -ring_height],
                [ring_radius / 2, -ring_height],
                [-ring_radius, 0.0],
                [0.0, 0.0],
                [ring_radius, 0.0],
                [-ring_radius / 2, ring_height],
                [ring_radius / 2, ring_height],
            ]
        )
        return {
            "mode": mode,
            "construction": "explicit_center_and_regular_hexagon",
            "region_radius": region_radius,
            "least_detection_radius": 1000.0,
            "ring_radius": ring_radius,
            "certified_cover_radius": region_radius / 2,
            "detection_clearance": 1000.0 - region_radius / 2,
            "points": points,
            "triangles": np.empty((0, 3), dtype=int),
            "cells": np.empty((0, 0, 2)),
            "proof": "central_disk_and_six_annular_sectors",
        }

    # Q4 retains its independently certified shifted triangular lattice.
    # One metre of clearance from the least allowed receiving radius.
    side = 999.0
    shift = np.array([0.12, 0.12])
    h = math.sqrt(3) * side / 2
    extent = math.ceil(2 * (region_radius + side) / side) + 3

    def xy(key):
        u, v = np.asarray(key, dtype=float) - shift
        return np.array([side * (u + v / 2), h * v])

    included = {}
    cells = []
    distances_in = []
    distances_out = []
    for i in range(-extent, extent + 1):
        for j in range(-extent, extent + 1):
            candidates = (
                ((i, j), (i + 1, j), (i, j + 1)),
                ((i + 1, j + 1), (i + 1, j), (i, j + 1)),
            )
            for keys3 in candidates:
                poly = np.array([xy(k) for k in keys3])
                distance = _convex_distance_to_origin(poly)
                if distance <= region_radius + 1e-7:
                    for key, p in zip(keys3, poly):
                        included[key] = p
                    cells.append(keys3)
                    distances_in.append(distance)
                else:
                    distances_out.append(distance)
    keys = sorted(included, key=lambda k: (included[k][1], included[k][0]))
    points = np.array([included[k] for k in keys])
    mapping = {key: i for i, key in enumerate(keys)}
    triangles = np.array([[mapping[k] for k in t] for t in cells], dtype=int)
    polygons = points[triangles]
    return {
        "mode": mode,
        "region_radius": region_radius,
        "least_detection_radius": 1000.0,
        "lattice_side": side,
        "lattice_shift": shift,
        "points": points,
        "triangles": triangles,
        "cells": polygons,
        "lattice_keys": np.array(keys, dtype=int),
        "max_included_cell_distance": max(distances_in),
        "min_excluded_cell_distance": min(distances_out),
        "enumeration_extent": extent,
    }


def cover_certificate(mode):
    """Return points, selected closed cells, and geometric audit information.

    For q4, triangles indexes points; cells has shape (33, 3, 2). For q3,
    the explicit ring construction uses an analytic sector proof, and cells
    and triangles are empty; certified_cover_radius is exactly 900 metres.
    Returned arrays are copies, so callers may reorder their local arrays.
    """
    return {
        key: value.copy() if isinstance(value, np.ndarray) else value
        for key, value in _certificate(_mode(mode)).items()
    }


def make_cover(mode):
    """Return 7 q3 or 25 q4 certified detection positions as an N x 2 array."""
    return _certificate(_mode(mode))["points"].copy()


def sector_clear_cover(
    origin, bearing_deg, max_range=1500.0, error_deg=1.0, clear_radius=20.0
):
    """Cover an initial bearing sector by guaranteed clear positions.

    The source must have distance <= max_range and bearing within error_deg.
    This construction requires no later detections and ignores source emission
    direction. Default arguments produce 100 locations in a column snake.
    Stop as soon as clear succeeds. Do not filter the locations to the search
    disk: covering centres are allowed to lie outside it.
    """
    if max_range <= 0 or clear_radius <= 0 or not 0 <= error_deg < 90:
        raise ValueError("positive lengths and 0 <= error_deg < 90 required")
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError("origin must be a finite point of shape (2,)")
    width_half = max_range * math.sin(math.radians(error_deg))
    safe_radius = clear_radius * (1 - 1e-9)
    choices = []
    for rows in range(1, math.ceil(2 * width_half / safe_radius) + 4):
        cell_halfheight = width_half / rows
        if cell_halfheight >= safe_radius:
            continue
        max_cell_width = 2 * math.sqrt(safe_radius**2 - cell_halfheight**2)
        cols = max(1, math.ceil(max_range / max_cell_width))
        choices.append((rows * cols, rows, cols))
    _, rows, cols = min(choices)
    xs = (np.arange(cols) + 0.5) * max_range / cols
    ys = -width_half + (np.arange(rows) + 0.5) * (2 * width_half / rows)
    local = np.array(
        [[x, y] for i, x in enumerate(xs) for y in (ys if i % 2 == 0 else ys[::-1])]
    )
    theta = math.radians(bearing_deg)
    rotation = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    return local @ rotation.T + origin


def _clip_axis(poly, axis, boundary, keep_less):
    if len(poly) == 0:
        return poly
    out = []
    previous = poly[-1]
    previous_value = (previous[axis] - boundary) * (1 if keep_less else -1)
    for current in poly:
        value = (current[axis] - boundary) * (1 if keep_less else -1)
        inside, previous_inside = value <= 1e-8, previous_value <= 1e-8
        if inside != previous_inside:
            denominator = current[axis] - previous[axis]
            if abs(denominator) > 1e-15:
                t = np.clip((boundary - previous[axis]) / denominator, 0, 1)
                out.append(previous + t * (current - previous))
        if inside:
            out.append(current)
        previous, previous_value = current, value
    return np.asarray(out, dtype=float).reshape(-1, 2)


def optical_cover(poly, spacing=26.0, angle=0.0):
    """Clear-cover a closed convex polygon using intersecting square cells.

    angle is in degrees. Every polygon point is within spacing/sqrt(2) of
    a returned point, so spacing=26 gives a strict margin below 20 metres.
    The polygon may be clipped beforehand by any additional valid constraint.
    For root's clear radius 20, spacing must not exceed 20*sqrt(2).
    """
    if not 0 < spacing <= 20 * math.sqrt(2):
        raise ValueError("0 < spacing <= 20*sqrt(2) required for 20 m clears")
    poly = np.asarray(poly, dtype=float)
    if poly.size == 0:
        return np.empty((0, 2))
    if poly.ndim != 2 or poly.shape[1] != 2 or not np.all(np.isfinite(poly)):
        raise ValueError("poly must have shape (N,2) with finite coordinates")
    theta = math.radians(angle)
    rotation = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    local = poly @ rotation
    lo = np.floor(local.min(axis=0) / spacing - 0.5).astype(int)
    hi = np.ceil(local.max(axis=0) / spacing + 0.5).astype(int)
    result = []
    half = spacing / 2
    for j in range(lo[1], hi[1] + 1):
        xs = range(lo[0], hi[0] + 1)
        if (j - lo[1]) % 2:
            xs = reversed(xs)
        for i in xs:
            x, y = i * spacing, j * spacing
            clipped = local
            for axis, bound, less in (
                (0, x + half, True),
                (0, x - half, False),
                (1, y + half, True),
                (1, y - half, False),
            ):
                clipped = _clip_axis(clipped, axis, bound, less)
                if len(clipped) == 0:
                    break
            if len(clipped):
                result.append([x, y])
    return np.asarray(result, dtype=float).reshape(-1, 2) @ rotation.T
