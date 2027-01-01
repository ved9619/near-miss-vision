#!/bin/sh
# Single-file, single-stream DeepStream 7.1 runner for Linux.
set -eu
video=$(realpath "${1:?provide a video file}")
out=${2:-results/nvidia}
ds=${DS_ROOT:-/opt/nvidia/deepstream/deepstream}
pgie="$ds/samples/configs/deepstream-app/config_infer_primary.txt"
tracker="$ds/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml"
command -v deepstream-app >/dev/null
test -f "$pgie" && test -f "$tracker" || { echo "Missing sample configs under $ds" >&2; exit 1; }
mkdir -p "$out"
out=$(realpath "$out")
mkdir "$out/tracks"
dims=$(python3 -c 'import cv2,sys
v=cv2.VideoCapture(sys.argv[1])
ok,im=v.read()
if not ok: raise SystemExit("Cannot decode input")
print("width=%d\nheight=%d" % im.shape[1::-1])' "$video")
uri=$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).as_uri())' "$video")
cat > "$out/run.ini" <<CONFIG
[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5
kitti-track-output-dir=$out/tracks
[source0]
enable=1
type=2
uri=$uri
[streammux]
batch-size=1
live-source=0
batched-push-timeout=40000
$dims
[primary-gie]
enable=1
gie-unique-id=1
batch-size=1
config-file=$pgie
[tracker]
enable=1
tracker-width=960
tracker-height=544
ll-lib-file=$ds/lib/libnvds_nvmultiobjecttracker.so
ll-config-file=$tracker
[tiled-display]
enable=0
[osd]
enable=0
[sink0]
enable=1
type=1
sync=0
CONFIG
deepstream-app -c "$out/run.ini"
python3 vision.py "$video" --tracks "$out/tracks" --out "$out"
