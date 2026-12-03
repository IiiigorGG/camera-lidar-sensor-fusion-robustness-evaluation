#!/bin/bash
set -e
REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
K=/root/OpenPCDet/data/kitti_painted
T=$K/training

source /root/miniconda3/etc/profile.d/conda.sh
conda activate pcdet

python $REPO/src/paint_kitti.py --seg maskrcnn --device cuda --velodyne_width 6 \
  --velodyne_dir $T/velodyne --image_dir $T/image_2 --calib_dir $T/calib --out $T/velodyne_maskrcnn
python $REPO/scripts/verify_painted.py $T/velodyne_maskrcnn --expected 7481

rm -rf $T/velodyne
mv $T/velodyne_maskrcnn $T/velodyne
rm -rf $K/gt_database $K/kitti_*infos*.pkl
bash $REPO/scripts/assemble_full.sh
