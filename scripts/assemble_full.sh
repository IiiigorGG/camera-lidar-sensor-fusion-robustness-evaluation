#!/bin/bash
set -e
REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
PCDET=/root/OpenPCDet
K=$PCDET/data/kitti_painted

source /root/miniconda3/etc/profile.d/conda.sh
conda activate pcdet
cd $PCDET

tr -d '\r' < $REPO/configs/kitti_dataset_painted.yaml > tools/cfgs/dataset_configs/kitti_dataset_painted.yaml
tr -d '\r' < $REPO/configs/pointpillar_painted_car.yaml > tools/cfgs/kitti_models/pointpillar_painted_car.yaml

mkdir -p $K/ImageSets $K/training/velodyne $K/training/calib $K/training/label_2 $K/training/image_2
rsync -a --ignore-existing $REPO/data/kitti_painted/training/velodyne/ $K/training/velodyne/
rsync -a --ignore-existing $REPO/data/calib/training/calib/ $K/training/calib/
rsync -a --ignore-existing $REPO/data/label_2/training/label_2/ $K/training/label_2/
rsync -a --ignore-existing $REPO/data/image_2/training/image_2/ $K/training/image_2/
cp data/kitti/ImageSets/train.txt data/kitti/ImageSets/val.txt $K/ImageSets/
: > $K/ImageSets/test.txt

grep -q "reshape(-1, 6)" pcdet/datasets/kitti/kitti_dataset.py || { echo "get_lidar still reads 4 columns"; exit 1; }
python $REPO/scripts/verify_painted.py $K/training/velodyne --expected 7481

if [ ! -f $K/kitti_dbinfos_train.pkl ]; then
  python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset_painted.yaml
fi
python $REPO/scripts/verify_painted.py --gt-database $K/gt_database
