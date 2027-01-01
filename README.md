# Near-Miss Vision

[![Open NVIDIA benchmark in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ved9619/near-miss-vision/blob/main/notebooks/NVIDIA.ipynb)

Choose a GPU runtime in Google Colab and run all cells to compare YOLOX on CPU and NVIDIA TensorRT. The [notebook](notebooks/NVIDIA.ipynb) checks GPU execution, exports both reports and downloads a ZIP with the metrics and annotated video. GPU availability varies. DeepStream and NvDCF are checked separately only if the SDK is installed.

**Review traffic encounters from a fixed camera.** TensorFlow or YOLOX detects road users, a tracker estimates their motion, and the offline dashboard ranks short clips for closer inspection.

[**Download the 18-second A40 walkthrough ↗**](https://raw.githubusercontent.com/ved9619/near-miss-vision/main/docs/demo.mp4) · [Source clip](docs/a40-input.mp4) · [Reproduce the demo](#reproduce-the-demo) · [NVIDIA setup](#optional-nvidia-workflow)

[![Vehicles on Germany’s A40 motorway with tracking boxes and velocity arrows](docs/motorway.gif)](https://raw.githubusercontent.com/ved9619/near-miss-vision/main/docs/demo.mp4)

The first 10 seconds show the annotated recording. At 0:10 the video switches to the event dashboard, then at 0:15 to the heatmap.

> **Footage credit** — [Motorway A40 – on bridge above the traffic](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm) by Kathinka Engels / Sounds of Changes, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The first 10 seconds were cropped to 960 × 540, muted and encoded at 15 fps. The walkthrough, GIF and screenshots add tracking overlays and report views.

## NVIDIA Tesla T4 benchmark

On Google Colab, TensorRT reduced median detection and tracking time from **79.16 ms to 18.86 ms** per frame, a **4.20× speedup**. Both pipelines processed all 150 frames of the same A40 recording and returned the same five review pairs, peak frames and priorities.

| YOLOX Nano + ByteTrack | Median per frame | 95th percentile | Full pipeline |
| --- | ---: | ---: | ---: |
| ONNX Runtime CPU | 79.16 ms | 120.39 ms | 6.59 fps |
| TensorRT FP32 on Tesla T4 | 18.86 ms | 42.69 ms | 13.26 fps |

The full pipeline includes video decoding, overlays, encoding and report generation. It excludes setup and engine compilation. At 13.26 fps, the GPU run still processed the 15 fps source slower than playback. This is one short benchmark. Agreement between engines does not establish near-miss accuracy.

[Recorded measurements and event IDs](docs/colab-t4.json) · [Run the benchmark](https://colab.research.google.com/github/ved9619/near-miss-vision/blob/main/notebooks/NVIDIA.ipynb)

We used TensorRT 10.16.1.11 and PyTorch 2.14.1 with CUDA 13.0. After five warm-ups per engine, the notebook checked 150 decoded frames per export, 155 total TensorRT calls, both reports in the ZIP archive and all 25 Python tests. DeepStream and NvDCF were skipped because the Colab runtime lacked the SDK.

## Traffic studio

[Install and run the studio](STUDIO.md) to upload an MP4, compare TensorFlow with YOLOX and ByteTrack, and reopen earlier analyses. The React and TypeScript interface connects to FastAPI. SQLite keeps local history, with an optional PostgreSQL deployment. On macOS, try the Core ML execution provider.

![Local traffic studio showing the Core ML run of the credited A40 recording](docs/studio.png)

The [measurement guide](STUDIO.md#road-geometry-and-motion) covers optical flow, candidate lane markings, calibrated speed, time to contact and post-encroachment time. The A40 sample has no surveyed calibration or ground-truth encounter labels.

## Validation on labelled traffic

We tested three tracking pipelines on 100 held-out frames of KITTI sequence 0006. YOLOX with Core ML and ByteTrack matched 182 of 349 eligible car boxes. Its estimated speed differed from the label-derived reference by 8.6 km/h on average across 80 matched observations. These measurements apply to this camera and sample only.

[Compare precision, recall, speed error and calibration methods](VALIDATION.md). The data has no near-miss labels, so the encounter flags still need human review.

## Review an encounter

The demo run flagged **three vehicle pairs in 10 seconds**. The highest-ranked pair, cars 39 and 41, first triggered at **7.67 s** and peaked at **8.00 s** with a review priority of **73/100**.

Look at the lanes on the right. As the cars travel away from the camera, perspective compresses the distance between them in the image. The projected gap of 1.1 pixels cannot establish their physical separation. These are candidates for review, not confirmed near-misses.

![Offline dashboard with ranked A40 encounters and the selected frame](docs/dashboard.png)

| Motion overlay | Encounter heatmap |
| --- | --- |
| ![Vehicle tracking on the A40](docs/preview.jpg) | ![Projected encounter locations over the first frame of the A40 recording](docs/density.png) |
| Each arrow represents 0.35 seconds of projected motion. Red marks pairs selected for review. | Each encounter contributes one projected midpoint at peak priority. Brighter areas show where flags cluster in the image. |

## Reproduce the demo

Use Python 3.12 from the repository root. The cropped [input video](docs/a40-input.mp4) is included. The download script verifies the pretrained [SSD MobileNet V2 model](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md) by SHA-256.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sh download.sh
python vision.py docs/a40-input.mp4 --confidence 0.66 --gap 18 --horizon 0.8 --out results/a40
python -m unittest -v
```

### Preview the footage and download clips

Open `results/a40/index.html` directly in Chrome. Select a pair and press play to watch the encounter, or expand **Play full recording** to watch the entire annotated video. The report uses H.264 MP4 for browser playback. Click **Download clip** to save its MP4. **Export all CSV** saves all events, regardless of the selected pair or sort order.

Use **Jump to peak** to pause at the highest-scoring frame. Switch to 0.5× or 0.25× speed to inspect movement. **Hide single-frame flags** leaves two of the three A40 candidates visible. The CSV column `hit_frames` counts frames that met the thresholds, including nonconsecutive frames grouped into the same event. The heatmap and CSV always include all events.

Keep the entire output folder together. Each `event-*.mp4.js` file contains an encoded copy of one clip for offline downloads. Opening the report from disk loads that copy only when you request the clip. The CSV is embedded in the HTML. Regenerate older reports with the command above to enable this behavior.

If you prefer localhost, run the following command from the repository root and open [the dashboard](http://127.0.0.1:8000/). In this mode the browser downloads the original MP4 and CSV files directly. Keep the terminal running while using the localhost link. Press Ctrl+C to stop the server.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory results/a40
```

Running `python vision.py` without a video still runs the separate synthetic smoke test.

### Test the dashboard

With Google Chrome installed, run these optional checks after generating the report. The script opens the report from disk and through a temporary loopback server. It verifies playback, peak seeking, filtering, ordering, narrow-screen layout and byte-for-byte downloads.

```sh
python -m pip install playwright
python check_dashboard.py results/a40
```

## Analyse your own footage

Use a fresh output folder for each recording. The defaults below are starting points. Tune them for the camera angle, resolution and density of traffic.

```sh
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

The experimental Linux runner targets DeepStream 7.1 with the SDK sample configs, models and a compatible NVIDIA GPU. Install NumPy, OpenCV and imageio-ffmpeg in the active Python environment. Run from the repository root with a fresh output directory and an unrotated constant-frame-rate video.

```sh
sh deepstream.sh traffic.mp4 results/gpu-run
```

This runs the SDK's sample TensorRT primary detector and [NvDCF tracker](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html), then replays their tracks through the same motion analysis. The detector and class set differ from the local TensorFlow model. Set `DS_ROOT` if the SDK is installed elsewhere. The runner expects the legacy stream muxer, a writable engine cache and the sample primary inference configuration.

To replay existing [DeepStream tracker exports](https://github.com/NVIDIA/DeepStream/blob/main/src/apps/sample_apps/deepstream-app/deepstream_app.c) on another machine, copy the original recording and the tracks directory, then run

```sh
python3 vision.py traffic.mp4 --tracks tracks --out results/replay
```

Use single-source, zero-based `00_000_000000.txt` files with one file per decoded frame, original video dimensions, no padding and no projected metadata. This path preserves tracker IDs and bypasses local detection. The importer is tested with simulated KITTI rows. The DeepStream runner still needs separate hardware validation. The Colab measurements above use TensorRT with ByteTrack.

## Method and limits

The model detects people, bicycles, motorcycles, cars, trucks and buses. Raise `--confidence` to suppress weaker detections or lower it to retain more candidates. Riders and bicycles may appear separately. Before tracking, the TensorFlow path keeps the highest-confidence car, bus or truck detection when boxes overlap by at least 80% intersection over union. This can suppress distinct vehicles when one obscures another. The tracker matches nearby same-class detections to predicted positions. It fits velocity to the last 0.6 seconds of bounding-box bottom centers. For relative position r and velocity v, closest approach occurs at −(r · v)/(v · v) under constant velocity. A warning requires relative speed of at least 5 px/s, positive time within the horizon and projected separation within the gap threshold.

Use constant-frame-rate footage above 5 fps. Tune the pixel threshold for the camera and resolution. Perspective, occlusion, tracking errors and turns can cause missed or false alerts. These point distances do not account for object size or measure physical clearance. Review flagged clips manually. Real-world accuracy has yet to be measured.
