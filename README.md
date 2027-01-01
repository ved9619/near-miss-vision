# Near-Miss Vision

Use TensorFlow, OpenCV and NumPy to review potentially close passes in recorded, fixed-camera traffic video.

![Synthetic crossing](docs/preview.jpg)

## Run locally

From the repository root with Python 3.12, run

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
sh download.sh
```

The download script fetches the COCO-trained [SSD MobileNet V2 320×320](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md) and verifies its SHA-256 checksum. TensorFlow runs the SavedModel locally on RGB frames. OpenCV handles video input, overlays and export. The demo uses color segmentation instead.

```sh
.venv/bin/python vision.py
.venv/bin/python vision.py traffic.mp4 --confidence 0.45 --gap 45 --horizon 2 --out results/traffic
.venv/bin/python -m unittest -v
```

Each run replaces review.mp4 and events.csv in the selected folder. The silent video shows tracks, velocity arrows and red circles at predicted closest approach. CSV times are seconds from the beginning of the clip. Each row groups warnings for a pair separated by at most half a second. Initial lead is the time to closest approach at the first warning. Minimum predicted gap is the smallest forecast during that event.

## Method and limits

The model detects people, bicycles, motorcycles, cars, trucks and buses. Raise `--confidence` to suppress weaker detections or lower it to retain more candidates. Riders and bicycles may appear separately. The tracker matches nearby same-class detections to predicted positions. It fits velocity to the last 0.6 seconds of bounding-box bottom centers. For relative position r and velocity v, closest approach occurs at −(r · v)/(v · v) under constant velocity. A warning requires relative speed of at least 5 px/s, positive time within the horizon and projected separation within the gap threshold.

Use constant-frame-rate footage above 5 fps. Tune the pixel threshold for the camera and resolution. Perspective, occlusion, tracking errors and turns can cause missed or false alerts. These point distances do not account for object size or measure physical clearance. Review flagged clips manually. Real-world accuracy has yet to be measured.
