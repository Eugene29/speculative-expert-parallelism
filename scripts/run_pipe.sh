#!/bin/bash
#SBATCH -A m5421_g -C gpu -N 2 --gpus-per-node 4 --ntasks-per-node 4
#SBATCH -J exp5-pipe -o logs/slurm-%j.out
# Exp 5: Tutel-style pipelined EP sweep. Extra args are passed to pipe_ep.py.
#   sbatch -q debug -t 00:30:00 scripts/run_pipe.sh --tokens 1024 --modes stock 2
cd /global/cfs/cdirs/m5421/eku/spec_ep_worktrees/tutel-pipeline

module load nccl/2.29.2-cu13
export NCCL_NET="AWS Libfabric"
export NCCL_SOCKET_IFNAME=hsn
export NCCL_CROSS_NIC=1
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_MR_CACHE_MONITOR=userfaultfd

export LOGS="logs/exp5_${SLURM_JOB_ID}_$(date +%H%M%S)"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29500
python="/dev/shm/spec-EP/bin/python"
mkdir -p "$LOGS"


srun -N $SLURM_NNODES -n $SLURM_NNODES --ntasks-per-node=1 bash -c "rm -rf /dev/shm/spec-EP; cp /global/cfs/cdirs/m5421/eku/envs/spec-EP.tar /dev/shm/ && tar -xf /dev/shm/spec-EP.tar -C /dev/shm"
source ~/conda_trick.sh

srun --ntasks-per-node=4 $python -u scripts/pipe_ep.py "$@" 2>&1 | tee "$LOGS/eager.log"
if [[ "${COMPILE:-1}" == 1 ]]; then
    srun --ntasks-per-node=4 $python -u scripts/pipe_ep.py --compile --modes stock 2 4 "$@" 2>&1 | tee "$LOGS/compiled.log"
fi
