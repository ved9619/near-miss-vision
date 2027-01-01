# Near-Miss Vision

**Find the few seconds of traffic footage worth reviewing.** Near-Miss Vision tracks road users in fixed-camera video, projects where pairs will pass closest, and saves ranked clips for human review.

[**Watch the 12-second demo ↗**](https://raw.githubusercontent.com/ved9619/near-miss-vision/main/docs/demo.mp4) · [Run the demo](#run-the-demo) · [Analyse your own footage](#analyse-your-own-footage) · [NVIDIA setup](#optional-nvidia-workflow)

[![Animated synthetic crossing with tracking arrows and projected closest positions](docs/crossing.gif)](https://raw.githubusercontent.com/ved9619/near-miss-vision/main/docs/demo.mp4)

At **1.12 seconds**, the car and pedestrian turn red. Their arrows show the current direction of travel. The two red circles mark where each would be at closest approach if both kept moving at the same velocity.

| Initial lead time | Minimum projected gap | Peak review priority |
| :---: | :---: | :---: |
| **1.96 s** | **25.9 px** | **65 / 100** |

These values come from one synthetic crossing. Color segmentation supplies the demo detections so you can try tracking and forecasting without downloading a model. The figures describe this encounter only.

## Review an encounter

The offline dashboard groups repeated warnings for the same pair. Select an event to see its peak frame, download the clip with up to a second of context on either side, or export the full event list.

![Offline dashboard showing car 1 and person 2 flagged from 1.12 to 3.08 seconds](docs/dashboard.png)

| Motion overlay | Encounter heatmap |
| --- | --- |
| ![Car and pedestrian approaching the crosswalk](docs/preview.jpg) | ![Bright spot at the lower edge of the crosswalk](docs/density.png) |
| The line connects the pair under review. Each arrow represents 0.35 seconds of projected motion. | Each encounter contributes one projected midpoint at peak priority. Here the only event falls near the lower edge of the crossing. |

## Run the demo

Use Python 3.12 from the repository root. The synthetic example only needs NumPy and OpenCV.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 opencv-python==4.12.0.88
python vision.py --out results/demo
python -m unittest -v
```

Open `results/demo/index.html` in your browser. Keep the report, CSV and videos together so the download links work. Use a new folder for each recording to avoid mixing old clips with new results.

## Analyse your own footage

With the virtual environment active, install TensorFlow and fetch the pretrained [SSD MobileNet V2 320×320 model](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md). The download script verifies the model archive's SHA-256 checksum.

```sh
python -m pip install -r requirements.txt
sh download.sh
python vision.py traffic.mp4 --confidence 0.45 --gap 45 --horizon 2 --out results/traffic
```

| Setting | Default | Meaning |
| --- | ---: | --- |
| `--confidence` | 0.45 | Minimum TensorFlow detection score |
| `--gap` | 45 px | Largest predicted separation that triggers review |
| `--horizon` | 2 s | How far ahead to project motion |

## Read the output

| File | Contents |
| --- | --- |
| `index.html` | Sortable event list with peak frames and clip downloads |
| `review.mp4` | Full recording with track IDs, speeds and forecasts |
| `event-001.mp4` and subsequent clips | Encounters ordered by peak priority |
| `events.csv` | Track pairs, timestamps, projected gaps, peak scores and locations |
| `heatmap.jpg` | Relative encounter density over the first frame |

**How ranking works.** Proximity contributes 60% of the score and urgency contributes 40%. Both are measured relative to the chosen thresholds. The report keeps the highest score per encounter and merges warnings for the same pair up to 0.5 seconds apart. A score of 65 is a review priority, not a 65% chance of collision.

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
