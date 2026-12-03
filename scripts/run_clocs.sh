#!/bin/bash
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
STAGE=${1:-all}
FRAMES=${FRAMES:-0}
C=$REPO/src/clocs

source /root/miniconda3/etc/profile.d/conda.sh
conda activate pcdet
cd /root/OpenPCDet/tools

if [ $STAGE = cands ] || [ $STAGE = all ]; then
  python $C/candidates.py --split train --lidar clean
  python $C/candidates.py --split val --lidar clean gaussian_noise@1 gaussian_noise@2 gaussian_noise@3 \
    beam_reduction@1 beam_reduction@2 beam_reduction@3
fi
if [ $STAGE = train ] || [ $STAGE = all ]; then
  python $C/train.py
fi
if [ $STAGE = eval ] || [ $STAGE = all ]; then
  python $C/evaluate.py --passthrough --model clocs_passthrough --configs clean --frames $FRAMES
  python $C/evaluate.py --model clocs --preset painted --frames $FRAMES
fi
