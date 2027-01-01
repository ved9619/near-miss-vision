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

## Review the results

Open `index.html` in the output folder. Select a pair to inspect its peak frame, download its clip with up to one second of context on either side, or sort the list chronologically. Use a fresh output folder for each run to avoid retaining older clips. Keep the HTML, CSV and MP4 files together.

| Output | What to inspect |
|---|---|
| `events.csv` | One row per encounter with track IDs, times and projected separation |
| `event-001.mp4` and subsequent clips | Encounters ranked by peak priority |
| `heatmap.jpg` | Relative density of projected encounter midpoints over the first frame |
| `review.mp4` | Complete annotated recording |

Priority is a heuristic from 0 to 100. Each frame gets 60% weight for proximity relative to the gap threshold and 40% for urgency relative to the forecast horizon. The report keeps the highest score per encounter. Scores depend on the thresholds and camera perspective. They do not estimate collision probability.

 The silent video shows tracks, velocity arrows and red circles at predicted closest approach. CSV times are seconds from the beginning of the clip. Each row groups warnings for a pair separated by at most half a second. Initial lead is the time to closest approach at the first warning. Minimum predicted gap is the smallest forecast during that event.

## Optional NVIDIA workflow

The experimental Linux runner targets DeepStream 7.1 with the SDK sample configs, models and a compatible NVIDIA GPU. Install NumPy and OpenCV in the active Python environment. Run from the repository root with a fresh output directory and an unrotated constant-frame-rate video.

```sh
sh deepstream.sh traffic.mp4 results/gpu-run
```

This runs the SDK's sample TensorRT primary detector and [NvDCF tracker](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html), then replays their tracks through the same motion analysis. The detector and class set differ from the local TensorFlow model. Set `DS_ROOT` if the SDK is installed elsewhere. The runner expects the legacy stream muxer, a writable engine cache and the sample primary inference configuration.

To replay existing [DeepStream tracker exports](https://github.com/NVIDIA/DeepStream/blob/main/src/apps/sample_apps/deepstream-app/deepstream_app.c) on another machine, copy the original recording and the tracks directory, then run

```sh
python3 vision.py traffic.mp4 --tracks tracks --out results/replay
```

Use single-source, zero-based `00_000_000000.txt` files with one file per decoded frame, original video dimensions, no padding and no projected metadata. This path preserves tracker IDs and bypasses local detection. The importer is tested with simulated KITTI rows. The GPU runner still needs hardware validation. No throughput or accuracy comparison has been made.

## Method and limits

The model detects people, bicycles, motorcycles, cars, trucks and buses. Raise `--confidence` to suppress weaker detections or lower it to retain more candidates. Riders and bicycles may appear separately. The tracker matches nearby same-class detections to predicted positions. It fits velocity to the last 0.6 seconds of bounding-box bottom centers. For relative position r and velocity v, closest approach occurs at −(r · v)/(v · v) under constant velocity. A warning requires relative speed of at least 5 px/s, positive time within the horizon and projected separation within the gap threshold.

Use constant-frame-rate footage above 5 fps. Tune the pixel threshold for the camera and resolution. Perspective, occlusion, tracking errors and turns can cause missed or false alerts. These point distances do not account for object size or measure physical clearance. Review flagged clips manually. Real-world accuracy has yet to be measured.
