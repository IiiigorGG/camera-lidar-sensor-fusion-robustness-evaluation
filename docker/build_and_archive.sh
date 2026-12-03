#!/bin/bash
set -e
cd "$(dirname "$0")/.."
TAG=$(git rev-parse --short HEAD)

docker build -f docker/Dockerfile.gpu -t sensor-fusion-gpu:$TAG -t sensor-fusion-gpu:latest .
docker build -f Dockerfile -t sensor-fusion-paint:$TAG -t sensor-fusion-paint:latest .
docker run --rm --gpus all sensor-fusion-gpu:$TAG bash /workspace/Sensor-Fusion/docker/smoke_test.sh

if [ -z "$SKIP_ARCHIVE" ]; then
  OUT=dist/$TAG
  mkdir -p $OUT
  docker save sensor-fusion-gpu:$TAG | gzip > $OUT/sensor-fusion-gpu_$TAG.tar.gz
  docker save sensor-fusion-paint:$TAG | gzip > $OUT/sensor-fusion-paint_$TAG.tar.gz
  git archive --format=tar.gz --prefix=Sensor-Fusion/ -o $OUT/sensor-fusion-src_$TAG.tar.gz HEAD
fi
