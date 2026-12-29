"""Local geometric audits, independent of official simulator outcomes.

Run tests: python -m unittest discover -s tests -p "test_coverage.py" -v
Regenerate evidence: python tests/test_coverage.py --write-evidence
"""

from functools import lru_cache
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coverage import cover_certificate, make_cover, optical_cover, sector_clear_cover


def unit(angles):
    return np.column_stack((np.cos(angles), np.sin(angles)))


def nearest(samples, points):
    return np.linalg.norm(samples[:, None] - points[None], axis=2).min(axis=1)


def visible_distances(samples, points, normals):
    delta = points[None] - samples[:, None]
    distance = np.linalg.norm(delta, axis=2)
    dot = np.einsum("npi,ni->np", delta, normals)
    # Exclude coincident stations: their bearing has no defined direction.
    valid = (dot >= -1e-8) & (distance > 1e-7)
    return np.where(valid, distance, np.inf).min(axis=1)


def directional_degeneracy(samples, points):
    normals = unit(np.arange(720) * (2 * math.pi / 720))
    maximum = 0.0
    largest_gap = 0.0
    for source in samples:
        repeated = np.repeat(source[None], len(normals), axis=0)
        maximum = max(
            maximum, float(visible_distances(repeated, points, normals).max())
        )
        delta = points - source
        lengths = np.linalg.norm(delta, axis=1)
        close = delta[(lengths <= 999 + 1e-7) & (lengths > 1e-7)]
        angles = np.sort(np.mod(np.arctan2(close[:, 1], close[:, 0]), 2 * math.pi))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * math.pi])
        largest_gap = max(largest_gap, math.degrees(float(gaps.max())))
    return {
        "source_points": len(samples),
        "directions_per_point": len(normals),
        "zero_distance_station_excluded": True,
        "max_distance_to_visible_station": maximum,
        "all_detected": maximum <= 999 + 1e-7,
        "maximum_angular_gap_of_nearby_nonzero_stations_deg": largest_gap,
        "all_directions_certified_by_gap_at_most_180_deg": largest_gap <= 180 + 1e-7,
    }


@lru_cache(maxsize=1)
def audit():
    rng = np.random.default_rng(20260911)
    circle_angles = np.arange(7200) * (2 * math.pi / 7200)
    boundary = 1800 * unit(circle_angles)
    result = {
        "evidence_type": "local_geometry_audit_not_official_simulator_results",
        "seed": 20260911,
        "reproduce": "python tests/test_coverage.py --write-evidence",
    }
    for mode in (3, 4):
        cert = cover_certificate(mode)
        points = cert["points"]
        samples = (
            1800
            * np.sqrt(rng.random(20000))[:, None]
            * unit(rng.uniform(0, 2 * math.pi, 20000))
        )
        distances = nearest(samples, points)
        entry = {
            "points": len(points),
            "cells": len(cert["cells"]),
            "random_samples": len(samples),
            "max_distance_to_nearest_point": float(distances.max()),
            "boundary_samples": len(boundary),
            "max_boundary_distance_to_nearest_point": float(
                nearest(boundary, points).max()
            ),
        }
        if mode == 3:
            worst = 1800 * unit(math.pi / 6 + np.arange(6) * math.pi / 3)
            worst_distances = nearest(worst, points)
            entry.update(
                {
                    "construction": cert["construction"],
                    "ring_radius": cert["ring_radius"],
                    "analytic_maximum_nearest_distance": 900.0,
                    "detection_clearance": 100.0,
                    "all_detected": bool(distances.max() <= 900 + 1e-7),
                    "boundary_all_within_900": bool(
                        nearest(boundary, points).max() <= 900 + 1e-7
                    ),
                    "analytic_worst_points": worst.tolist(),
                    "worst_point_nearest_distances": worst_distances.tolist(),
                }
            )
        else:
            random_visible = visible_distances(
                samples, points, unit(rng.uniform(0, 2 * math.pi, len(samples)))
            )
            # Include the difficult outward boundary direction, inward and both
            # tangents, plus independently drawn radiation directions.
            radiation_angles = [
                circle_angles,
                circle_angles + math.pi,
                circle_angles + math.pi / 2,
                circle_angles - math.pi / 2,
                rng.uniform(0, 2 * math.pi, len(boundary)),
            ]
            boundary_visible = np.concatenate(
                [visible_distances(boundary, points, unit(a)) for a in radiation_angles]
            )
            entry.update(
                {
                    "all_detected": bool(random_visible.max() <= 999 + 1e-7),
                    "max_distance_to_visible_station": float(random_visible.max()),
                    "boundary_direction_cases": len(boundary_visible),
                    "boundary_all_detected": bool(boundary_visible.max() <= 999 + 1e-7),
                    "max_boundary_distance_to_visible_station": float(
                        boundary_visible.max()
                    ),
                    "max_included_cell_distance": cert["max_included_cell_distance"],
                    "min_excluded_cell_distance": cert["min_excluded_cell_distance"],
                }
            )
            vertices = points[np.linalg.norm(points, axis=1) <= 1800 + 1e-7]
            edges = sorted(
                {
                    tuple(sorted((int(a), int(b))))
                    for t in cert["triangles"]
                    for a, b in zip(t, np.roll(t, -1))
                }
            )
            midpoints = np.array([(points[a] + points[b]) / 2 for a, b in edges])
            midpoints = midpoints[np.linalg.norm(midpoints, axis=1) <= 1800 + 1e-7]
            entry["lattice_vertex_degeneracy"] = directional_degeneracy(
                vertices, points
            )
            entry["triangle_edge_degeneracy"] = directional_degeneracy(
                midpoints, points
            )
        result[str(mode)] = entry

    for error in (1.0, 1.005):
        origin = np.array([30.0, -55.0])
        bearing = 357.4
        points = sector_clear_cover(origin, bearing, error_deg=error)
        b = 1500 * math.sin(math.radians(error))
        theta = math.radians(bearing)
        rotation = np.array(
            [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
        )
        local_corners = np.array([[0, -b], [1500, -b], [1500, b], [0, b]])
        corners = local_corners @ rotation.T + origin
        angles = theta + rng.uniform(-math.radians(error), math.radians(error), 20000)
        samples = origin + rng.uniform(0, 1500, (20000, 1)) * unit(angles)
        path = np.vstack([origin, points])
        result[f"sector_{error:g}"] = {
            "points": len(points),
            "random_samples": len(samples),
            "cell_cover_radius": math.hypot(15, b / 2),
            "max_random_nearest_distance": float(nearest(samples, points).max()),
            "max_rectangle_corner_nearest_distance": float(
                nearest(corners, points).max()
            ),
            "snake_movement_m": float(
                np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            ),
        }

    optical_cases = {
        "rectangle": np.array([[0, -26.18], [1500, -26.18], [1500, 26.18], [0, 26.18]]),
        "thin_polygon": np.array([[0, 0], [600, 0.0001], [600, 0.0002], [0, 0.0001]]),
        "triangle": np.array([[-20, -30], [180, 70], [80, 80]]),
        "line": np.array([[0, 0], [500, 1]]),
        "point": np.array([[19.2, -28.7]]),
    }
    optical = {}
    for name, poly in optical_cases.items():
        weights = rng.dirichlet(np.ones(len(poly)), size=2000)
        interior = weights @ poly
        # Check vertices and every closed edge as well as interior samples.
        edge_samples = np.concatenate(
            [
                (1 - np.linspace(0, 1, 101)[:, None]) * p
                + np.linspace(0, 1, 101)[:, None] * q
                for p, q in zip(poly, np.roll(poly, -1, axis=0))
            ]
        )
        samples = np.vstack([interior, edge_samples])
        for angle in (0.0, 17.0, 90.0):
            points = optical_cover(poly, angle=angle)
            optical[f"{name}_angle_{angle:g}"] = {
                "points": len(points),
                "sample_count": len(samples),
                "analytic_cell_cover_radius": 26 / math.sqrt(2),
                "max_sample_nearest_distance": float(nearest(samples, points).max()),
            }
    result["optical"] = optical
    return result


class CoverageTests(unittest.TestCase):
    def test_q3_exact_ring_and_900_m_cover(self):
        cert = cover_certificate(3)
        points = make_cover(3)
        self.assertEqual(points.shape, (7, 2))
        self.assertEqual(len(cert["cells"]), 0)
        norms = np.sort(np.linalg.norm(points, axis=1))
        np.testing.assert_allclose(
            norms, [0] + [1800 * math.cos(math.pi / 6)] * 6, atol=1e-9
        )
        entry = audit()["3"]
        self.assertTrue(entry["all_detected"])
        self.assertTrue(entry["boundary_all_within_900"])
        np.testing.assert_allclose(
            entry["worst_point_nearest_distances"], 900, atol=1e-8
        )

    def test_q4_random_boundary_and_directional_degeneracy(self):
        cert = cover_certificate(4)
        self.assertEqual(cert["points"].shape, (25, 2))
        self.assertEqual(cert["triangles"].shape, (33, 3))
        entry = audit()["4"]
        self.assertTrue(entry["all_detected"])
        self.assertTrue(entry["boundary_all_detected"])
        self.assertGreater(entry["min_excluded_cell_distance"], 1800)
        for key in ("lattice_vertex_degeneracy", "triangle_edge_degeneracy"):
            self.assertTrue(entry[key]["all_detected"])
            self.assertTrue(
                entry[key]["all_directions_certified_by_gap_at_most_180_deg"]
            )

    def test_sector_clear_covers_rounding_margin(self):
        for key in ("sector_1", "sector_1.005"):
            entry = audit()[key]
            self.assertEqual(entry["points"], 100)
            self.assertLess(entry["cell_cover_radius"], 20)
            self.assertLessEqual(
                entry["max_random_nearest_distance"], entry["cell_cover_radius"] + 1e-7
            )
            self.assertAlmostEqual(
                entry["max_rectangle_corner_nearest_distance"],
                entry["cell_cover_radius"],
                places=7,
            )

    def test_optical_covers_boundaries_and_degenerate_polygons(self):
        for name, entry in audit()["optical"].items():
            with self.subTest(case=name):
                self.assertGreater(entry["points"], 0)
                self.assertLessEqual(
                    entry["max_sample_nearest_distance"],
                    entry["analytic_cell_cover_radius"] + 1e-7,
                )
                self.assertLess(entry["analytic_cell_cover_radius"], 20)
        self.assertEqual(optical_cover([]).shape, (0, 2))
        with self.assertRaises(ValueError):
            optical_cover([[0, 0]], spacing=30)

    def test_certificate_arrays_are_independent(self):
        original = make_cover(3)
        local = cover_certificate(3)
        local["points"][:] = 0
        np.testing.assert_array_equal(make_cover(3), original)


def write_evidence():
    serializable = lambda x: x.tolist() if isinstance(x, np.ndarray) else x
    certificate = {
        str(mode): {k: serializable(v) for k, v in cover_certificate(mode).items()}
        for mode in (3, 4)
    }
    (ROOT / "notes" / "coverage_certificate.json").write_text(
        json.dumps(certificate, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (ROOT / "notes" / "coverage_audit.json").write_text(
        json.dumps(audit(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    write = "--write-evidence" in sys.argv
    if write:
        sys.argv.remove("--write-evidence")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CoverageTests)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if outcome.wasSuccessful() and write:
        write_evidence()
        print("Wrote notes/coverage_certificate.json and notes/coverage_audit.json")
    raise SystemExit(0 if outcome.wasSuccessful() else 1)
