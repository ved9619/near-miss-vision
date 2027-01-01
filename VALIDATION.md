# Validation on labelled traffic

[Raw aggregate metrics](docs/kitti-validation.json) · [Validation code](validate_kitti.py) · [KITTI tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)

## What the numbers measure

This is a local car-tracking and road-plane check on part of KITTI training sequence 0006. The camera is nearly stationary for the selected 15 seconds. The maximum horizontal platform speed in the OXTS records was 0.009 m/s. We used the [nominal 10 Hz capture rate](https://www.cvlibs.net/datasets/kitti/setup.php).

The first 50 frames provide calibration data. The last 100 frames contain **349 eligible car boxes**, including repeated observations of the same cars. They were held out from the road-plane fit. The sequence is short, and some vehicles span both intervals.

| Pipeline | TP / FP / FN | Precision | Recall | Identity switches | MOTA |
| --- | ---: | ---: | ---: | ---: | ---: |
| TensorFlow SSD, position tracking | 82 / 2 / 267 | 97.6% | 23.5% | 8 | 20.6% |
| YOLOX CPU, ByteTrack | 182 / 53 / 167 | 77.4% | 52.1% | 3 | 36.1% |
| YOLOX Core ML, ByteTrack | 182 / 52 / 167 | 77.8% | 52.1% | 3 | 36.4% |

We used the same thresholds as the A40 examples, 0.66 for SSD and 0.30 for ByteTrack. Each frame uses one-to-one matching at intersection over union ≥ 0.5 for car boxes at least 25 pixels tall. An identity change counts against the last match for that ground-truth ID. The score counts unmatched car predictions even in DontCare regions or over vans. These are project-specific metrics, not official KITTI leaderboard scores. Differences reflect both detection and tracking settings.

**Interpretation.** SSD made few false detections but missed more than three quarters of the labelled car boxes. Both YOLOX runs recovered 100 more matches, with more false positives. KITTI supplies object tracks, not adjudicated near-miss labels. Neither precision nor recall above expresses near-miss accuracy. Validating that claim needs independently reviewed encounter intervals and pair identities, including ordinary traffic and missed conflicts.

## Physical measurement check

We used the rectified left colour camera matrix P2 and 46 annotated ground contact centres from frames 0–49 at depths between 6 and 45 metres. A least-squares road plane maps image coordinates into the camera's X–Z plane. On 178 later labelled observations at depths of 7–32 m, the mean absolute vertical plane residual was 0.039 m. This residual measures agreement with plane height only.

| Matched observations inside the calibration area | Mean position error | Mean absolute speed error |
| --- | ---: | ---: |
| TensorFlow SSD | 0.75 m (32 samples) | 12.01 km/h (30 samples) |
| YOLOX CPU | 1.19 m (92 samples) | 8.70 km/h (80 samples) |
| YOLOX Core ML | 1.18 m (92 samples) | 8.60 km/h (80 samples) |

The estimator maps the pixel box bottom centre onto the road plane. Only tracks with enough recent samples inside the calibration polygon produce speeds. Reference speed uses displacement of the annotated 3D bottom centre over six frames (0.6 s). The reference is an estimate from labels, not radar. Samples differ across pipelines. Perspective, box jitter and the offset between the visible bumper and the annotated centre affect the estimates. Do not use these results for enforcement or safety decisions.

This calibration is specific to KITTI 0006. It cannot be reused on A40 or another camera. Survey visible ground points for each new view, validate with independent measurements, and recalibrate after cropping, resizing or moving the camera. This experiment leaves collision radii and conflict zones unset. It does not validate TTC or PET.

## Reproduce

Install the studio dependencies and model weights following [the setup guide](STUDIO.md). Obtain the tracking data from [KITTI](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) under its usage terms. Keep source images, telemetry and annotations outside Git. Place the following files below a local `training` directory.

- `image_02/0006/000000.png` through `000149.png`
- `calib/0006.txt`
- `oxts/0006.txt`
- `label_02/0006.txt`

```sh
python validate_kitti.py results/kitti/training --engine yolo --out results/kitti/yolo
python validate_kitti.py results/kitti/training --engine tensorflow --out results/kitti/tensorflow
# macOS only
python validate_kitti.py results/kitti/training --engine coreml --out results/kitti/coreml
```

Each run writes calibration.json, validation.json, tracks.csv and a visual report. Keep those outputs local. Only aggregate results are included here. The data comes from the KITTI Vision Benchmark Suite, Andreas Geiger, Philip Lenz and Raquel Urtasun, “Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite,” CVPR 2012.

## NVIDIA runtime verification

With DeepStream 7.1 and the SDK samples installed on an NVIDIA Linux host, activate the project environment and run the command below from the repository root. Choose a new output directory.

```sh
python verify_nvidia.py results/gpu-run
```

This invokes the real DeepStream application on the A40 sample, captures the version and runtime log, replays the tracker output, and checks that an identity lasted at least three frames, all 150 frames decode and the report exists. A successful run creates verification.json. The current Apple Silicon and hosted CPU tests do not verify NVIDIA execution.
