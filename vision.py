import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from nvidia import NvidiaTracks
from report import report
from road import Diagnostics
from video import VideoWriter

LABELS = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
MODEL = (
    Path(__file__).parent / "models/ssd_mobilenet_v2_320x320_coco17_tpu-8/saved_model"
)
MINT, GOLD, RED = (170, 222, 60), (60, 188, 252), (85, 85, 255)


def decode(boxes, classes, scores, height, width, threshold):
    # SSD can return the same vehicle under multiple COCO labels.
    vehicles = []
    for index in np.argsort(-np.asarray(scores), kind="stable"):
        (top, left, bottom, right), cls, score = (
            boxes[index],
            classes[index],
            scores[index],
        )
        if cls in LABELS and score >= threshold:
            box = np.clip([left, top, right, bottom], 0, 1)
            pixels = (box * [width, height, width, height]).astype(int)
            pixels = np.minimum(pixels, [width - 1, height - 1] * 2)
            if pixels[0] < pixels[2] and pixels[1] < pixels[3]:
                if cls in (3, 6, 8):
                    if any(overlap(pixels, prior) >= 0.8 for prior in vehicles):
                        continue
                    vehicles.append(pixels)
                yield LABELS[cls], pixels


def overlap(a, b):
    """Intersection over union for two positive-area xyxy boxes."""
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = np.prod(size)
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    return intersection / union


def detector(threshold=0.45):
    if not (MODEL / "saved_model.pb").exists():
        raise SystemExit("Missing TensorFlow model. Run sh download.sh first.")
    import tensorflow as tf

    model = tf.saved_model.load(str(MODEL))

    def detect(frame):
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        result = model.signatures["serving_default"](tf.convert_to_tensor(rgb[None]))
        count = int(result["num_detections"][0])
        arrays = [
            result["detection_" + key][0, :count].numpy()
            for key in ("boxes", "classes", "scores")
        ]
        return decode(*arrays, *frame.shape[:2], threshold)

    detect.confidence = threshold
    return detect


def scene(t):
    im = np.full((540, 960, 3), (46, 38, 31), np.uint8)
    im[195:395] = (74, 63, 55)
    for x in range(0, 960, 80):
        cv.rectangle(im, (x, 290), (x + 40, 293), (136, 126, 116), -1)
    for y in range(203, 390, 25):
        cv.rectangle(im, (445, y), (515, y + 12), (112, 102, 94), -1)
    x, y = round(60 + 140 * t), round(105 + 70 * t)
    cv.rectangle(im, (x - 30, 311), (x + 30, 345), MINT, -1)
    cv.rectangle(im, (x - 13, 314), (x + 15, 342), (51, 44, 36), -1)
    cv.circle(im, (480, y - 9), 9, GOLD, -1)
    return im


def colors(im):
    for label, color in [("car", MINT), ("person", GOLD)]:
        x, y, w, h = cv.boundingRect(cv.inRange(im, color, color))
        if w:
            yield label, np.array([x, y, x + w - 1, y + h - 1])


class Track:
    def __init__(self, label):
        self.label = label
        self.history = []
        self.v = np.zeros(2)

    def update(self, t, box):
        self.box = box
        self.p = np.array([(box[0] + box[2]) / 2, box[3]])
        self.history.append((t, self.p))
        self.history = [(s, p) for s, p in self.history if t - s <= 0.6]
        self.last = t
        self.ready = len(self.history) >= 3 and t - self.history[0][0] >= 0.2
        if self.ready:
            times, points = zip(*self.history)
            dt = np.array(times) - np.mean(times)
            self.v = dt @ np.array(points) / (dt @ dt)


class Tracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def step(self, t, detections):
        self.tracks = {i: a for i, a in self.tracks.items() if t - a.last <= 0.5}
        pending = dict(enumerate(detections))
        costs = []
        for i, a in self.tracks.items():
            prediction = a.p + a.v * (t - a.last)
            for j, (label, (x, y, r, b)) in pending.items():
                distance = np.linalg.norm(prediction - [(x + r) / 2, b])
                if label == a.label and distance < max(30, r - x, b - y):
                    costs.append((distance, i, j))
        visible = {}
        for _, i, j in sorted(costs):
            if i not in visible and j in pending:
                self.tracks[i].update(t, pending.pop(j)[1])
                visible[i] = self.tracks[i]
        for label, box in pending.values():
            a = Track(label)
            a.update(t, box)
            visible[self.next_id] = self.tracks[self.next_id] = a
            self.next_id += 1
        return visible


def forecast(offset, velocity, horizon, gap):
    speed2 = velocity @ velocity
    if speed2 < 25:
        return
    seconds = -(offset @ velocity) / speed2
    if 0 < seconds <= horizon:
        distance = np.linalg.norm(offset + seconds * velocity)
        if distance <= gap:
            return seconds, distance


def point(p):
    return tuple(np.rint(p).astype(int))


def caption(im, s, xy, color=(245, 245, 245)):
    cv.putText(im, s, xy, cv.FONT_HERSHEY_SIMPLEX, 0.57, color, 1, cv.LINE_AA)


def analyze(
    frames,
    fps,
    detect,
    out,
    horizon,
    gap,
    demo,
    external=None,
    *,
    byte=None,
    calibration=None,
    flow=False,
    lanes=False,
    log=False,
):
    from engines import ByteTracker, Yolo

    timings = []
    started = perf_counter()
    tracker = Tracker() if byte is None else ByteTracker(fps, byte, Track)
    events, recent = [], {}
    writer = None
    out.mkdir(parents=True, exist_ok=True)
    diagnostics = Diagnostics(out, calibration, flow, lanes)
    try:
        for n, im in enumerate(frames):
            if writer is None:
                background = im.copy()
                writer = VideoWriter(out / "review.mp4", fps, im.shape[1::-1])
            t = n / fps
            before = perf_counter()
            if external:
                tracks = external.step(t, n, Track)
            else:
                detections = list(detect(im))
                if isinstance(detect, Yolo) and byte is None:
                    detections = [(label, box) for label, box, score in detections]
                tracks = tracker.step(t, detections)
            timings.append(1000 * (perf_counter() - before))
            diagnostics.step(im, n, fps, tracks, horizon)
            alerts = set()
            for (i, a), (j, b) in combinations(sorted(tracks.items()), 2):
                if not (a.ready and b.ready):
                    continue
                hit = forecast(b.p - a.p, b.v - a.v, horizon, gap)
                if hit is None:
                    continue
                seconds, distance = hit
                alerts.update([i, j])
                cv.line(im, point(a.p), point(b.p), RED, 2)
                for obj in [a, b]:
                    cv.circle(im, point(obj.p + seconds * obj.v), 7, RED, 2)
                event = recent.get((i, j))
                if event is None or t - event["end_s"] > 0.5:
                    event = dict(
                        start_s=t,
                        end_s=t,
                        first=f"{a.label} {i}",
                        second=f"{b.label} {j}",
                        initial_lead_s=seconds,
                        min_predicted_gap_px=distance,
                        priority=-1,
                        hit_frames=0,
                    )
                    recent[i, j] = event
                    events.append(event)
                priority = round(
                    100 * (1 - 0.6 * distance / gap - 0.4 * seconds / horizon)
                )
                if priority > event["priority"]:
                    x, y = point((a.p + b.p + seconds * (a.v + b.v)) / 2)
                    event.update(
                        priority=priority,
                        peak_frame=n,
                        peak_s=t,
                        x_px=int(x),
                        y_px=int(y),
                    )
                event["hit_frames"] += 1
                event["end_s"] = t
                event["min_predicted_gap_px"] = min(
                    event["min_predicted_gap_px"], distance
                )
            for i, a in tracks.items():
                c = RED if i in alerts else MINT
                x, y, r, b = a.box
                cv.rectangle(im, (x, y), (r, b), c, 2)
                caption(
                    im,
                    f"{a.label} {i}   {np.linalg.norm(a.v):.0f} px/s",
                    (x, max(20, y - 9)),
                    c,
                )
                cv.polylines(im, [np.int32([p for _, p in a.history])], False, c, 2)
                cv.arrowedLine(
                    im, point(a.p), point(a.p + 0.35 * a.v), c, 2, tipLength=0.25
                )
            cv.rectangle(im, (0, 0), (im.shape[1], 48), (30, 24, 19), -1)
            caption(
                im, "NEAR-MISS VISION" + ("   /   SYNTHETIC" if demo else ""), (16, 31)
            )
            caption(
                im,
                f"{t:05.2f}s   " + ("REVIEW" if alerts else "TRACKING"),
                (im.shape[1] - 200, 31),
                RED if alerts else MINT,
            )
            writer.write(im)
        if writer is None:
            raise ValueError("No readable video frames")
    finally:
        diagnostics.close()
        if writer is not None:
            writer.release()
    with (out / "events.csv").open("w", newline="") as f:
        rows = csv.DictWriter(
            f,
            "start_s end_s first second initial_lead_s min_predicted_gap_px priority peak_frame peak_s x_px y_px hit_frames".split(),
        )
        rows.writeheader()
        for event in events:
            rows.writerow(
                {
                    k: round(v, 3) if not isinstance(v, str) else v
                    for k, v in event.items()
                }
            )
    source = "SYNTHETIC" if demo else ("DEEPSTREAM" if external else "TENSORFLOW")
    source = getattr(detect, "source", source)
    if byte is not None:
        source += " / BYTETRACK"
    report(out, events, background, (n + 1) / fps, source)
    summary = dict(
        frames=n + 1,
        candidates=len(events),
        fps_total=(n + 1) / (perf_counter() - started),
        median_tracking_ms=float(np.median(timings)),
        p95_tracking_ms=float(np.percentile(timings, 95)),
    )
    params = dict(
        source=source,
        horizon=horizon,
        gap=gap,
        flow=flow,
        lanes=lanes,
        calibrated=bool(calibration),
        confidence=getattr(detect, "confidence", None),
    )
    (out / "metrics.json").write_text(json.dumps({**summary, **params}, indent=2))
    if log:
        import mlflow

        mlflow.set_tracking_uri((out.parent / "experiments").resolve().as_uri())
        with mlflow.start_run(run_name=out.name):
            mlflow.log_params(params)
            mlflow.log_metrics(summary)
    print(f"{len(events)} candidate(s) in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", help="Omit for synthetic demo")
    parser.add_argument("--gap", type=float, default=45)
    parser.add_argument("--horizon", type=float, default=2)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument(
        "--tracks", type=Path, help="DeepStream KITTI tracking directory"
    )
    parser.add_argument(
        "--engine", choices=["tensorflow", "yolo", "coreml"], default="tensorflow"
    )
    parser.add_argument("--bytetrack", action="store_true")
    parser.add_argument("--calibration", type=Path)
    for flag in ("flow", "lanes", "mlflow"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    options = dict(
        flow=args.flow, lanes=args.lanes, calibration=args.calibration, log=args.mlflow
    )
    if args.engine != "tensorflow" and (not args.video or args.tracks):
        parser.error("YOLOX needs a video without imported tracks")
    if args.bytetrack and (
        args.engine == "tensorflow" or not 0.1 <= args.confidence < 0.9
    ):
        parser.error("ByteTrack needs yolo or coreml and a confidence in [0.1,0.9)")
    if args.tracks and not args.video:
        parser.error("--tracks requires the original video")
    if not 0 <= args.confidence <= 1:
        parser.error("Confidence must be between 0 and 1")
    if args.gap <= 0 or args.horizon <= 0:
        parser.error("Use positive thresholds")
    if args.video:
        source = Path(args.video).resolve()
        if source.parent == args.out.resolve() and (
            source.name.lower() == "review.mp4" or source.match("event-*.mp4")
        ):
            parser.error("Choose a different output folder to preserve the input")
        cap = cv.VideoCapture(args.video)
        try:
            fps = cap.get(cv.CAP_PROP_FPS)
            if not cap.isOpened() or fps <= 0:
                parser.error("Cannot read input video or frame rate")
            frames = (frame for ok, frame in iter(cap.read, (False, None)))
            external = NvidiaTracks(args.tracks) if args.tracks else None
            if args.engine == "tensorflow":
                detect = None if external else detector(args.confidence)
            else:
                from engines import Yolo

                detect = Yolo(args.confidence, args.engine == "coreml", args.bytetrack)
            analyze(
                frames,
                fps,
                detect,
                args.out,
                args.horizon,
                args.gap,
                False,
                external,
                byte=args.confidence if args.bytetrack else None,
                **options,
            )
        finally:
            cap.release()
    else:
        analyze(
            (scene(n / 25) for n in range(150)),
            25,
            colors,
            args.out,
            args.horizon,
            args.gap,
            True,
            **options,
        )
