# Run the traffic studio

Use Python 3.12, Node 22.12+ and npm. From the repository root on macOS or Linux run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r extras.txt
sh download-yolo.sh
sh download.sh
npm --prefix web ci
npm --prefix web run build
python -m uvicorn api:app --host 127.0.0.1 --port 8010
```

Open [Studio](http://127.0.0.1:8010) or [FastAPI's interactive reference](http://127.0.0.1:8010/docs). Run the A40 example without selecting a file, or submit a trusted MP4 up to 100 MiB. Start with a short fixed-camera recording. A single worker handles one job at a time with a 30-minute timeout. Refresh the page to return to previous runs. Failed jobs leave an analysis.log inside their run directory.

This is a local tool without sign-in. Keep it on loopback and use recordings you have permission to analyse. Uploaded inputs are removed after processing. The annotated videos, event clips, metadata and database remain under `results/studio`. Many flagged pairs can generate substantial disk usage.

## Choose a pipeline

| Pipeline | A40 candidates | Median detection and tracking | 95th percentile |
| --- | ---: | ---: | ---: |
| TensorFlow SSD + position tracker | 3 | 24.7 ms | 36.2 ms |
| YOLOX Nano + ByteTrack on CPU | 4 | 15.5 ms | 16.2 ms |
| YOLOX Nano + ByteTrack with Core ML | 5 | 7.6 ms | 9.4 ms |

One local Apple Silicon run per configuration, 150 frames from the included A40 clip, 18 px gap and 0.8 s horizon. Timing excludes model initialization, decoding, drawing and report export. Hardware load and provider precision can affect results. Core ML is requested through ONNX Runtime with CPU fallback. No specific Neural Engine utilization is assumed. These timings compare complete detector/tracker combinations. Candidate counts do not establish accuracy.

```sh
python vision.py docs/a40-input.mp4 --engine yolo --bytetrack --confidence .30 --gap 18 --horizon .8 --out results/cpu --mlflow
python vision.py docs/a40-input.mp4 --engine coreml --bytetrack --confidence .30 --gap 18 --horizon .8 --out results/apple
python vision.py docs/a40-input.mp4 --engine tensorflow --confidence .66 --gap 18 --horizon .8 --out results/tf
```

The [YOLOX Nano weights](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) are downloaded separately and checksum verified. Supervision's ByteTrack uses a Kalman motion model per class. It can associate weak detections above 0.1 to existing tracks. Its threshold for new identities is the activation confidence plus 0.1. Omitting `--bytetrack` uses the baseline association method. Core ML requires macOS. TensorFlow remains the CLI default.

Every run writes `metrics.json` and `tracks.csv`. The optional `--mlflow` flag logs metrics and parameters to a local MLflow file store in the output folder's parent under `experiments/`. The API saves run summaries and event rows via SQLAlchemy in SQLite by default. `GET /api/runs` returns the latest 100 runs. Use `POST /api/runs` with multipart fields to submit a job.

## Road geometry and motion

```sh
python vision.py --calibration synthetic-road.json --flow --lanes --out results/geometry
```

The supplied calibration describes **only the synthetic example**. For real footage, measure four corners on a flat road surface. Provide image coordinates and their matching ground coordinates in metres, both in perimeter order, along with exact image width and height. Set radii for relevant classes and draw named conflict polygons in the same metric coordinates. Validate against independent measurements. Do not use the synthetic scale on real footage.

- `tracks.csv` adds estimated road positions and speed in km/h when the complete velocity history lies within the calibration polygon. Otherwise metric fields are empty.
- `contacts.csv` records predicted time to contact within the horizon using constant ground-plane velocities and circular footprints around bottom-centre estimates. Zero represents overlapping modelled footprints.
- `zones.csv` reports observed post-encroachment time from one track leaving a zone to another entering. A disappearing track alone cannot establish an exit. Sampling rate, zone size and unstable identities can bias estimates.
- `--flow` records sparse Lucas–Kanade motion near each track anchor in pixels per second as a diagnostic.
- `--lanes` overlays possible white road-marking segments from edges and a Hough transform and saves `lines.csv`. Cars and shadows can produce spurious segments. This does not classify lane changes.

The dashboard's priority score continues to use projected image-space separation. Calibrated TTC and PET are separate diagnostic exports. They are not validated safety alerts.

## Evaluation and tests

```sh
python -m unittest -v
python -m unittest discover -s integration -v
python evaluate.py labels.csv results/cpu/tracks.csv
```

The last command requires independent, exhaustively labelled frames. Use the header `frame,id,label,left,top,right,bottom` with zero-based frame numbers, persistent IDs and pixel coordinates. Include a row with only the frame number for a labelled empty frame. Unlabelled frames are ignored. One-to-one, same-class matching at IoU ≥ 0.5 yields precision, recall, FP, FN, identity switches and MOTA for track boxes. ID changes are counted since the last match. This does not evaluate encounter-level false alarms. Those require labelled encounters. No A40 ground truth is bundled.

## Docker and PostgreSQL

For the optional CPU-only deployment, stop the local API to free port 8010, then run

```sh
export POSTGRES_PASSWORD="$(openssl rand -hex 24)"
docker compose up --build
```

Keep the password for the existing database volume on subsequent starts. Only the studio port is bound to loopback. PostgreSQL stores run records and event metadata. A separate volume holds videos and reports. The container build downloads both models. Use `docker compose down` to stop the stack and preserve volumes. The [Linux Compose test](https://github.com/ved9619/near-miss-vision/actions/runs/53176135428) verified PostgreSQL event counts, history persistence after the studio restarted and playback of all 150 output frames.
