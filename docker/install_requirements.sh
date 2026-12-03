#!/bin/bash
REQ=$1
CU=https://download.pytorch.org/whl/cu118
if ! pip install -r $REQ --extra-index-url $CU; then
  while read -r req; do
    pip install --no-deps $req --extra-index-url $CU || echo $req >> /root/pip_skipped.txt
  done < $REQ
fi
