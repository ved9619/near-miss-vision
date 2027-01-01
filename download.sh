set -eu
mkdir -p models
for file in deploy.prototxt mobilenet_iter_73000.caffemodel
do
  curl -fL --retry 2 "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/$file" -o "models/$file"
done
