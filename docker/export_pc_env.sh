#!/bin/bash
set -e
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate pcdet

git -C /root/OpenPCDet rev-parse HEAD > $HERE/openpcdet.ref
git -C /root/OpenPCDet diff HEAD > $HERE/openpcdet.patch
pip freeze --exclude-editable | grep -v " @ " > $HERE/requirements-gpu.lock
