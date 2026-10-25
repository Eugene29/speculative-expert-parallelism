#!/bin/bash
# Time precomputed placements on real nodes. Run inside an allocation:
#   salloc -N 2 -q interactive -t 00:30:00 -C gpu --gpus-per-node 4 -A m5421_g \
#       bash benchmark/all2all/run_placements.sh RUN_DIR LAYER SLOTS.npz [REPEATS]
cd "$(dirname "$0")/../.."
RUN_DIR=$1 LAYER=$2 SLOTS=$3 REPEATS=${4:-3}

# NCCL + RDMA libraries (same setup as run.sh).
module load nccl/2.29.2-cu13
export NCCL_NET="AWS Libfabric"
export NCCL_SOCKET_IFNAME=hsn
export NCCL_CROSS_NIC=1
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_MR_CACHE_MONITOR=userfaultfd
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29500

sbcast -f /global/cfs/cdirs/m5421/eku/envs/spec-EP.tar /dev/shm/spec-EP.tar
srun --ntasks-per-node=1 tar -xf /dev/shm/spec-EP.tar -C /dev/shm
module load conda
source ~/conda_trick.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

for i in $(seq "$REPEATS"); do
    echo "=== repeat $i"
    srun --ntasks-per-node=4 python -u benchmark/all2all/premptive_partition.py "$RUN_DIR" "$LAYER" "$SLOTS"
done
