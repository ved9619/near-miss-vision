"""YOLOX Nano inference and class-aware ByteTrack association."""

from pathlib import Path

import cv2 as cv
import numpy as np

CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class Yolo:
    def __init__(self, confidence, coreml=False, byte=False):
        import onnxruntime as ort

        self.confidence = confidence
        self.threshold = 0.1 if byte else confidence
        self.source = "YOLOX / " + ("CORE ML" if coreml else "CPU")
        path = Path(__file__).parent / "models/yolox_nano.onnx"
        if not path.exists():
            raise FileNotFoundError("Run sh download-yolo.sh first")
        providers = ["CPUExecutionProvider"]
        if coreml:
            providers.insert(0, "CoreMLExecutionProvider")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        if providers[0] not in self.session.get_providers():
            raise RuntimeError(f"{providers[0]} unavailable")
        self.name = self.session.get_inputs()[0].name
        grids, strides = [], []
        for stride in (8, 16, 32):
            side = 416 // stride
            y, x = np.mgrid[:side, :side]
            grids.append(np.stack((x, y), -1).reshape(-1, 2))
            strides.extend([stride] * side**2)
        self.grid = np.vstack(grids)
        self.stride = np.array(strides)[:, None]

    def __call__(self, frame):
        h, w = frame.shape[:2]
        scale = 416 / max(h, w)
        image = np.full((416, 416, 3), 114, np.float32)
        resized = cv.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
        image[: resized.shape[0], : resized.shape[1]] = resized
        pred = self.session.run(None, {self.name: image.transpose(2, 0, 1)[None]})[0][0]
        ids = pred[:, 5:].argmax(1)
        scores = pred[:, 4] * pred[np.arange(len(pred)), ids + 5]
        centers = (pred[:, :2] + self.grid) * self.stride / scale
        sizes = np.exp(pred[:, 2:4]) * self.stride / scale
        boxes = np.column_stack((centers - sizes / 2, sizes))
        hits = []
        for group in ((0,), (1,), (3,), (2, 5, 7)):
            idx = np.flatnonzero(np.isin(ids, group) & (scores >= self.threshold))
            if not len(idx):
                continue
            for j in cv.dnn.NMSBoxes(
                boxes[idx].tolist(), scores[idx].tolist(), self.threshold, 0.5
            ):
                i = idx[int(j)]
                x, y, bw, bh = boxes[i]
                box = np.clip(
                    [x, y, x + bw, y + bh], 0, [w - 1, h - 1, w - 1, h - 1]
                ).astype(int)
                if np.all(box[2:] > box[:2]):
                    hits.append((CLASSES[ids[i]], box, float(scores[i])))
        return hits


class ByteTracker:
    def __init__(self, fps, threshold, track_type):
        from supervision import ByteTrack

        self.engines = {
            name: ByteTrack(frame_rate=round(fps), track_activation_threshold=threshold)
            for name in CLASSES.values()
        }
        self.tracks = {}
        self.track_type = track_type

    def step(self, t, detections):
        self.tracks = {i: a for i, a in self.tracks.items() if t - a.last <= 0.6}
        visible = {}
        for index, (label, engine) in enumerate(self.engines.items()):
            rows = [[*box, score] for name, box, score in detections if name == label]
            for item in engine.update_with_tensors(
                np.asarray(rows, float).reshape(-1, 5)
            ):
                if item.external_track_id < 0:
                    continue
                key = item.external_track_id * len(self.engines) + index
                if key not in self.tracks:
                    self.tracks[key] = self.track_type(label)
                visible[key] = self.tracks[key]
                visible[key].update(t, np.rint(item.tlbr).astype(int))
        return visible
