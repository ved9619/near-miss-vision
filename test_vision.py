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


class TensorFlowOutputTests(unittest.TestCase):
    def test_coco_labels_and_coordinates(self):
        from vision import decode
        boxes = [[.25, .1, .75, 1.1]] * 4
        hits = list(decode(boxes, [8., 3., 17., 1.], [.9, .2, .9, .6], 100, 200, .45))
        self.assertEqual([name for name, _ in hits], ['truck', 'person'])
        np.testing.assert_array_equal(hits[0][1], [20, 25, 199, 75])

    def test_empty_box(self):
        from vision import decode
        self.assertEqual(list(decode([[0, 0, 0, 1]], [3], [.9], 100, 200, .45)), [])

    def test_vehicle_duplicate_keeps_highest_confidence(self):
        from vision import decode
        boxes = [[.1, .1, .5, .5], [.11, .11, .49, .49]]
        hits = list(decode(boxes, [3, 8], [.6, .85], 100, 100, .45))
        self.assertEqual([label for label, _ in hits], ['truck'])

    def test_adjacent_vehicles_survive(self):
        from vision import decode
        boxes = [[.1, .1, .5, .5], [.1, .45, .5, .8]]
        hits = list(decode(boxes, [3, 3], [.8, .7], 100, 100, .45))
        self.assertEqual(len(hits), 2)

    def test_person_and_bicycle_are_independent(self):
        from vision import decode
        hits = list(decode([[0, 0, 1, 1]]*2, [1, 2], [.8, .7], 100, 100, .45))
        self.assertEqual([label for label, _ in hits], ['person', 'bicycle'])
