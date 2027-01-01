set -eu
mkdir -p models
model=ssd_mobilenet_v2_320x320_coco17_tpu-8
archive=models/ssd.tar.gz
if [ ! -f "$archive" ]; then
  curl -fL --retry 2 "https://storage.googleapis.com/download.tensorflow.org/models/object_detection/tf2/20200711/$model.tar.gz" -o "$archive.part"
  mv "$archive.part" "$archive"
fi
echo "03ece682a93cba351681e27e3d45d620b995fe474c3079ac5d14c9681acef015  $archive" | shasum -a 256 -c -
tar -xzf "$archive" -C models "$model/saved_model"
