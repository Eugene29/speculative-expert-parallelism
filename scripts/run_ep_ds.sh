#!/bin/bash
# Run on a GPU node, e.g.:
#   srun -N 1 -n 1 -c 128 -q interactive -t 01:00:00 -C gpu --gpus 4 -A m5421_g scripts/run_ep_ds.sh
set -e
ROOT=/global/cfs/cdirs/m5421/eku/speculative_expert_parallelism
ENV=/global/cfs/cdirs/m5421/eku/envs/spec-EP
NGPU=${NGPU:-4}
export OMP_NUM_THREADS=8
export TRITON_CACHE_DIR=/tmp/$USER/triton  # flock fails on CFS
cd $ROOT
$ENV/bin/torchrun --nproc_per_node $NGPU scripts/run_ep_ds.py \
    --model-path $ROOT/models/Qwen3.6-35B-A3B \
    --deepspeed $ROOT/configs/qwen_ep.json \
    --out-dir $ROOT/profiles "$@"
