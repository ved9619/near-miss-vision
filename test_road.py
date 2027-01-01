import json
import unittest
from pathlib import Path

import numpy as np

from road import Road, ttc
from vision import Track


class Geometry(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("synthetic-road.json").read_text())
        self.road = Road(self.config)

    def test_contact(self):
        self.assertAlmostEqual(ttc(np.array([10.0, 0]), np.array([-2.0, 0]), 2), 4)

    def test_miss(self):
        self.assertIsNone(ttc(np.array([10.0, 3]), np.array([-2.0, 0]), 2))
        self.assertIsNone(ttc(np.array([10.0, 0]), np.array([2.0, 0]), 2))

    def test_stationary(self):
        self.assertEqual(ttc(np.zeros(2), np.zeros(2), 1), 0)
        self.assertIsNone(ttc(np.ones(2), np.zeros(2), 1))

    def test_velocity(self):
        a = Track("car")
        for n in range(5):
            a.update(n * 0.1, np.array([n * 10, 10, n * 10 + 20, 20]))
        p, v = self.road.motion(a)
        np.testing.assert_allclose(p, [5, 2], atol=0.001)
        np.testing.assert_allclose(v * 3.6, [36, 0], atol=0.001)
        a.update(0.5, np.array([960, 0, 990, 20]))
        self.assertIsNone(self.road.motion(a))

    def test_degenerate(self):
        self.config["pixels"] = [[1, 1]] * 4
        with self.assertRaises(ValueError):
            Road(self.config)

    def test_zone(self):
        inside = np.array([48.0, 34.0])
        outside = np.array([42.0, 34.0])
        list(self.road.visits(0, {1: inside}))
        list(self.road.visits(1, {1: outside}))
        self.assertEqual(
            list(self.road.visits(1.5, {2: inside})), [("crossing", 1, 2, 1, 1.5, 0.5)]
        )

    def test_missing_track_is_not_exit(self):
        list(self.road.visits(0, {1: np.array([48.0, 34.0])}))
        list(self.road.visits(1, {}))
        self.assertEqual(list(self.road.visits(2, {2: np.array([48.0, 34.0])})), [])
