#!/usr/bin/env bash
# One-time setup on C550: clone the pinned GeoPT source and download GeoPT-8L weights.
# Dependencies already present in the camp image: torch 2.8.0+metax3.9.0.8, numpy, scipy,
# pandas, matplotlib, einops, tqdm.  A tiny timm stub is provided inside train_geopt.py, so
# installing vtk/timm/h5py (only needed by the upstream full-volume preprocessing) is NOT required.
set -euo pipefail
source "$(dirname "$0")/env.sh"

mkdir -p /data/aero_work/repo /data/aero_work/data /data/aero_work/data_np /data/aero_work/runs

if [ ! -d /data/aero_work/repo/GeoPT/.git ]; then
  git clone https://github.com/Physics-Scaling/GeoPT.git /data/aero_work/repo/GeoPT
fi
cd /data/aero_work/repo/GeoPT
git checkout --detach 9984f359fd44b6332c03ca55ab2e659e0c6e899d

mkdir -p checkpoints
if [ ! -s checkpoints/GeoPT_8layers.pt ]; then
  curl -sL --retry 3 -o checkpoints/GeoPT_8layers.pt \
    https://hf-mirror.com/GeoPT/GeoPT_Pretrained_Models/resolve/main/GeoPT_8layers.pt
fi
ls -lh checkpoints/GeoPT_8layers.pt
python - <<'PY'
import sys, os
sys.path.insert(0, '/data/aero_work/repo/GeoPT')
import torch
sd = torch.load('/data/aero_work/repo/GeoPT/checkpoints/GeoPT_8layers.pt', map_location='cpu')
print('weights tensors:', len(sd), 'placeholder:', tuple(sd['placeholder'].shape))
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
PY
echo SETUP_OK
