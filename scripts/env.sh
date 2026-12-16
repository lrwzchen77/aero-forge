#!/usr/bin/env bash
# C550 runtime environment (non-interactive SSH shells must source this explicitly;
# otherwise torch fails with "libmpi.so.40: cannot open shared object file").
export HOME=/root
export MACA_PATH=/opt/maca
export PATH=/opt/conda/bin:/opt/conda/condabin:/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/opt/mxdriver/lib:${LIBRARY_PATH:-}
export TORCHDYNAMO_DISABLE=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/huggingface_home
export GEOPT_DIR=/data/aero_work/repo/GeoPT
