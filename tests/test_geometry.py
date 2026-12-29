"""Meaningful geometric regression checks using independent brute-force MECs.

Run: python -m unittest discover -s tests -p "test_geometry.py" -v
No simulator connection or hidden cases are used.
"""

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import geometry as g


def brute_circle(points):
    """Independent exhaustive two/three-point support enumeration."""
    points = np.asarray(points, float)
    candidates = []
    for a, b in itertools.combinations(points, 2):
        center = (a + b) / 2
        candidates.append((center, float(np.linalg.norm(a - center))))
    for a, b, c in itertools.combinations(points, 3):
        matrix = 2 * np.array([b - a, c - a])
        if abs(np.linalg.det(matrix)) < 1e-8:
            continue
        rhs = np.array([np.dot(b, b) - np.dot(a, a), np.dot(c, c) - np.dot(a, a)])
        center = np.linalg.solve(matrix, rhs)
        candidates.append((center, float(np.linalg.norm(a - center))))
    valid = [
        (c, r)
        for c, r in candidates
        if np.linalg.norm(points - c, axis=1).max() <= r + 1e-6
    ]
    return min(valid, key=lambda item: item[1])


class GeometryTests(unittest.TestCase):
    def test_equilateral_disproves_diameter_circle(self):
        triangle = np.array([[0, 0], [40, 0], [20, 20 * math.sqrt(3)]])
        self.assertAlmostEqual(g.polygon_diameter(triangle), 40, places=9)
        center, radius = g.minimum_enclosing_circle(triangle)
        self.assertAlmostEqual(radius, 40 / math.sqrt(3), places=9)
        self.assertGreater(radius, 20)
        a, b, diameter = g.farthest_pair(triangle)
        self.assertGreater(
            np.linalg.norm(triangle - (a + b) / 2, axis=1).max(), diameter / 2
        )

    def test_degenerate_and_empty_inputs(self):
        for points, expected in [
            ([[0, 0], [1, 0], [2, 0]], 1.0),
            ([[0, 0], [2, 0], [2, 2], [0, 2]], math.sqrt(2)),
            ([[7, 8]], 0.0),
            ([[7, 8], [7, 8]], 0.0),
        ]:
            center, radius = g.minimum_enclosing_circle(points)
            self.assertAlmostEqual(radius, expected, places=9)
            self.assertLessEqual(
                np.linalg.norm(np.asarray(points) - center, axis=1).max(), radius + 1e-8
            )
        center, radius = g.minimum_enclosing_circle([])
        self.assertTrue(np.isnan(center).all())
        self.assertTrue(math.isnan(radius))

    def test_random_mec_against_independent_exhaustive_solver(self):
        rng = np.random.default_rng(623)
        for _ in range(120):
            points = rng.normal(size=(int(rng.integers(2, 12)), 2)) * 1000
            _, expected = brute_circle(points)
            center, actual = g.minimum_enclosing_circle(points)
            self.assertAlmostEqual(actual, expected, delta=1e-5)
            self.assertLessEqual(
                np.linalg.norm(points - center, axis=1).max(), actual + 1e-7
            )

    def test_bearing_errors_and_quantization_preserve_truth(self):
        rng = np.random.default_rng(20260910)
        for _ in range(80):
            target = rng.uniform(-1000, 1000, 2)
            observations = []
            for _ in range(3):
                angle = rng.uniform(-math.pi, math.pi)
                distance = rng.uniform(50, 1499)
                station = target - distance * np.array(
                    [math.cos(angle), math.sin(angle)]
                )
                report = round(math.degrees(angle) + rng.uniform(-1, 1), 2) % 360
                observations.append((*station, report))
            poly = g.bearing_polygon(observations, max_range=1500)
            self.assertGreater(len(poly), 0)
            for i, point in enumerate(poly):
                edge = poly[(i + 1) % len(poly)] - point
                delta = target - point
                self.assertGreaterEqual(edge[0] * delta[1] - edge[1] * delta[0], -1e-4)
            center, radius = g.minimum_enclosing_circle(poly)
            self.assertLessEqual(np.linalg.norm(target - center), radius + 1e-7)

    def test_wraparound_and_conflicting_observations(self):
        target = np.array([1000.0, -0.5])
        poly = g.bearing_polygon([(0, 0, 359.99)], max_range=1500)
        center, radius = g.minimum_enclosing_circle(poly)
        self.assertLessEqual(np.linalg.norm(target - center), radius)
        # These forward wedges cannot intersect: x >= 100 and x <= -100.
        inconsistent = g.bearing_polygon([(100, 0, 0), (-100, 0, 180)])
        self.assertEqual(len(inconsistent), 0)

    def test_guaranteed_reception_and_certified_crossing_angle(self):
        source_poly = g.bearing_polygon([(0, 0, 0)], max_range=1500)
        stations = g.guaranteed_second_region(source_poly)
        self.assertGreater(len(stations), 0)
        max_distance = np.linalg.norm(
            stations[:, None, :] - source_poly[None, :, :], axis=2
        ).max()
        self.assertLessEqual(max_distance, 1000 + 1e-7)
        scores = [
            g.crossing_angle_lower_bound(source_poly, [0, 0], q, 0) for q in stations
        ]
        second = stations[int(np.argmax(scores))]
        bound = max(scores)
        self.assertGreater(bound, 35)
        rng = np.random.default_rng(404)
        for _ in range(10000):
            angle = rng.uniform(-math.radians(1.005), math.radians(1.005))
            target = rng.uniform(1, 1500) * np.array([math.cos(angle), math.sin(angle)])
            a, b = target, target - second
            sine = abs(a[0] * b[1] - a[1] * b[0]) / (
                np.linalg.norm(a) * np.linalg.norm(b)
            )
            actual = math.degrees(math.asin(min(1, sine)))
            self.assertGreaterEqual(actual, bound - 1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
