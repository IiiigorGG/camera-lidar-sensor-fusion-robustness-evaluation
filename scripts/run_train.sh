#!/bin/bash
MODE=${1:-full}
if [ $MODE = trial ]; then EPOCHS=2; else EPOCHS=80; fi
REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
LOG=/root/train_$MODE.log
CFG=cfgs/kitti_models/pointpillar_painted_car.yaml
CKPT=../output/kitti_models/pointpillar_painted_car/$MODE/ckpt/checkpoint_epoch_$EPOCHS.pth

source /root/miniconda3/etc/profile.d/conda.sh
conda activate pcdet
export NUMBA_ENABLE_CUDASIM=1
cd /root/OpenPCDet/tools

for try in $(seq 1 20); do
  python $REPO/scripts/pcdet_train_cpu.py --cfg_file $CFG --pretrained_model ../checkpoints/pointpillar_7728.pth \
    --batch_size 8 --epochs $EPOCHS --workers 8 --extra_tag $MODE 2>&1 | tee -a $LOG
  [ -f $CKPT ] && break
  sleep 15
done

if ! grep -q "Epoch $EPOCHS has been evaluated" $LOG; then
  python $REPO/scripts/pcdet_test_cpu.py --cfg_file $CFG --ckpt $CKPT --batch_size 8 --workers 8 \
    --extra_tag $MODE 2>&1 | tee -a $LOG
fi
