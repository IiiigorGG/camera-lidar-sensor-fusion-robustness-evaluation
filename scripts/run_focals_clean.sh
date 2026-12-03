#!/bin/bash
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
CKPT=/root/OpenPCDet/checkpoints/voxelrcnn_focal_multimodal.pth

source /root/miniconda3/etc/profile.d/conda.sh
conda activate pcdet

[ -f $CKPT ] || gdown 1M7IUosz4q4qHKEZeRLIIBQ6Wj1-0Wjdg -O $CKPT
tr -d '\r' < $REPO/configs/voxel_rcnn_focal_multimodal_eval.yaml \
  > /root/OpenPCDet/tools/cfgs/kitti_models/voxel_rcnn_focal_multimodal_eval.yaml

cd /root/OpenPCDet/tools
python $REPO/scripts/robustness_sweep.py --model focals_conv_f \
  --cfg_file cfgs/kitti_models/voxel_rcnn_focal_multimodal_eval.yaml --ckpt $CKPT \
  --configs ${@:-clean} --frames ${FRAMES:-0} --batch_size 4 --workers 4
