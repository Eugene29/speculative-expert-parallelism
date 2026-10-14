#!/bin/bash
# Run a specep entry point with one task per GPU inside an existing Slurm allocation.
#
#   scripts/slurm/launch.sh <nodes> <tasks-per-node> scripts/bench_ep.py --mode decode ...
#
# Works from inside the allocation, or from a login node with SLURM_JOB_ID exported.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ENV=${SPECEP_ENV:-/global/cfs/cdirs/m5421/eku/envs/spec-EP}
NODES=$1
TASKS_PER_NODE=$2
shift 2

export PYTHONPATH=$ROOT/src
export OMP_NUM_THREADS=8
export TRITON_CACHE_DIR=/tmp/$USER/triton  # flock fails on CFS
export NCCL_SOCKET_IFNAME=hsn              # cross-node NCCL traffic goes over the Slingshot NICs
export MASTER_ADDR=$(scontrol show hostnames "$(squeue -j "$SLURM_JOB_ID" -h -o %N)" | head -1)

cd "$ROOT"
exec srun --jobid "$SLURM_JOB_ID" -N "$NODES" --ntasks-per-node "$TASKS_PER_NODE" -c 32 \
    --gpus-per-node "$TASKS_PER_NODE" --gpu-bind=none --kill-on-bad-exit=1 \
    "$ENV/bin/python" -u "$@"
