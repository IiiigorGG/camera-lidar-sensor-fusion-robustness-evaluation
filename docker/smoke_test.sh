#!/bin/bash
set -e
REPO=/workspace/Sensor-Fusion
cd /root/OpenPCDet/tools

python -c "
import inspect, torch, kornia, spconv.pytorch
from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from pcdet.ops.iou3d_nms import iou3d_nms_cuda
print('torch', torch.__version__, 'gpu', torch.cuda.is_available())
assert 'reshape(-1, 6)' in inspect.getsource(KittiDataset.get_lidar)
"
PYTHONPATH=$REPO/src:$REPO/scripts python -c "import perturb.dataset, clocs.fusion, robustness_sweep"

if [ -d /root/OpenPCDet/data/kitti_painted/training ]; then
  python $REPO/scripts/check_perturb.py guard
  python $REPO/scripts/check_perturb.py isolation
fi
echo ok
