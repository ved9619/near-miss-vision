#!/bin/sh
set -eu
mkdir -p models
file=models/yolox_nano.onnx
curl -fL --retry 2 https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx -o "$file.part"
echo "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d  $file.part" | shasum -a 256 -c -
mv "$file.part" "$file"
