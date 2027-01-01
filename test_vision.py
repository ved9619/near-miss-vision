import unittest
import numpy as np
from vision import forecast, Tracker, scene, colors


class MotionTests(unittest.TestCase):
    def check_pair(self, position, velocity):
        return forecast(np.array(position), np.array(velocity), 2, 45)

    def test_parallel(self):
        self.assertIsNone(self.check_pair([10, 5], [0, 0]))

    def test_diverging(self):
        self.assertIsNone(self.check_pair([10, 0], [15, 0]))

    def test_far_pass(self):
        self.assertIsNone(self.check_pair([50, 60], [-50, 0]))

    def test_late(self):
        self.assertIsNone(self.check_pair([100, 0], [-20, 0]))

    def test_crossing(self):
        tracker = Tracker()
        for n in range(51):
            tracks = tracker.step(n/25, colors(scene(n/25)))
        car, person = tracks[1], tracks[2]
        self.assertTrue(car.ready and person.ready)
        lead, gap = self.check_pair(person.p-car.p, person.v-car.v)
        self.assertAlmostEqual(lead, 1.086, delta=.03)
        self.assertAlmostEqual(gap, 26.83, delta=1)
