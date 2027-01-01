"""Read single-source deepstream-app KITTI tracking exports."""
from pathlib import Path
import numpy as np

ROAD = {'vehicle','car','bus','truck','person','pedestrian','bicycle','motorcycle','twowheeler'}


class NvidiaTracks:
    def __init__(self, directory):
        self.root = Path(directory)
        if not (self.root / '00_000_000000.txt').is_file():
            raise ValueError('Expected a zero-based single-source KITTI track export')
        self.tracks = {}

    def step(self, t, frame, track_type):
        path = self.root / f'00_000_{frame:06d}.txt'
        self.tracks = {i:a for i,a in self.tracks.items() if t-a.last <= .5}
        visible = {}
        for line in path.read_text().splitlines():
            fields = line.split()
            if not fields or fields[0].lower() not in ROAD:
                continue
            if len(fields) < 17:
                raise ValueError(f'Expected KITTI tracking rows in {path}')
            label, key = fields[0].lower(), int(fields[1])
            if key in (-1, 2**64-1):
                continue
            box = np.rint(np.array(fields[5:9], dtype=float)).astype(int)
            if key in visible or np.any(box[2:] <= box[:2]):
                raise ValueError(f'Invalid or duplicate track in {path}')
            if key not in self.tracks:
                self.tracks[key] = track_type(label)
            visible[key] = self.tracks[key]
            visible[key].update(t, box)
        return visible
