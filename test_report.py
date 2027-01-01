import base64
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
from nvidia import NvidiaTracks
from vision import analyze, colors, scene, Track


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_deepstream_replay(self):
        for n in range(100):
            rows = []
            for key, (label, box) in enumerate(colors(scene(n/25)), 41):
                coords = ' '.join(map(str, box))
                rows.append(f'{label} {key} 0 0 0 {coords} 0 0 0 0 0 0 0 0.9')
            (self.root / f'00_000_{n:06d}.txt').write_text('\n'.join(rows))
        analyze((scene(n/25) for n in range(100)), 25, None, self.root,
                2, 45, False, NvidiaTracks(self.root))
        with (self.root/'events.csv').open() as f:
            event, = csv.DictReader(f)
        self.assertEqual(event['first'], 'car 41')
        self.assertEqual(event['second'], 'person 42')
        self.assertAlmostEqual(float(event['initial_lead_s']), 1.96, delta=.02)
        self.assertTrue(0 < int(event['priority']) <= 100)
        clip = cv.VideoCapture(str(self.root/'event-001.mp4'))
        self.assertTrue(clip.read()[0])
        codec = int(clip.get(cv.CAP_PROP_FOURCC)).to_bytes(4, 'little').lower()
        self.assertIn(codec, (b'avc1', b'h264'))
        clip.release()
        html = (self.root/'index.html').read_text()
        self.assertIn('DEEPSTREAM', html)
        csv_data = base64.b64encode((self.root/'events.csv').read_bytes()).decode()
        self.assertIn(csv_data, html)
        payload = (self.root/'event-001.mp4.js').read_text()
        encoded = base64.b64encode((self.root/'event-001.mp4').read_bytes()).decode()
        self.assertEqual(payload, f'saveClip("event-001.mp4","{encoded}");')
        self.assertIsNotNone(cv.imread(str(self.root/'heatmap.jpg')))

    def test_no_alerts(self):
        analyze([scene(0) for _ in range(10)], 25, colors, self.root, 2, 45, True)
        self.assertIn('const events=[]', (self.root/'index.html').read_text())

    def test_reject_detector_only_export(self):
        (self.root/'00_000_000000.txt').write_text('car ' + '0 '*15)
        with self.assertRaises(ValueError):
            NvidiaTracks(self.root).step(0, 0, Track)
