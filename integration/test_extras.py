import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from engines import ByteTracker
from evaluate import match
from vision import Track


class OptionalTests(unittest.TestCase):
    def test_matching(self):
        b = np.array([0, 0, 10, 10])
        gt = {0: [("a", "car", b)], 1: [("a", "car", b)], 2: []}
        pred = {0: [("1", "car", b)], 1: [("2", "car", b)], 2: [("3", "truck", b)]}
        result = match(gt, pred)
        self.assertEqual(result["id_switches"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["mota"], 0)

    def test_byte(self):
        tracker = ByteTracker(25, 0.3, Track)
        box = np.array([0, 0, 50, 50])
        ids = list(tracker.step(0, [("car", box, 0.9)]))
        self.assertEqual(len(ids), 1)
        self.assertEqual(list(tracker.step(0.04, [("car", box, 0.2)])), ids)
        self.assertEqual(tracker.step(0.08, []), {})
        self.assertEqual(list(tracker.step(0.12, [("car", box, 0.9)])), ids)

    def test_api(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {"RUN_DIR": tmp, "DATABASE_URL": "sqlite:///" + tmp + "/test.db"},
            ),
        ):
            import api

            client = TestClient(api.app)
            self.assertEqual(client.get("/api/runs").json()["runs"], [])
            self.assertEqual(
                client.post("/api/runs", data={"engine": "unknown"}).status_code, 422
            )
            self.assertEqual(
                client.post(
                    "/api/runs", files={"video": ("bad.mp4", b"bad")}
                ).status_code,
                422,
            )
            self.assertEqual(
                client.get("/reports/" + "a" * 32 + "/analysis.log").status_code, 404
            )
            self.assertEqual(
                client.post(
                    "/api/runs", headers={"sec-fetch-site": "cross-site"}
                ).status_code,
                403,
            )
            self.assertFalse(api.busy.locked())
            api.db.dispose()
