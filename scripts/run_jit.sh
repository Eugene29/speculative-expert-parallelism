#!/bin/bash
#SBATCH -A m5421_g
#SBATCH -C gpu
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -q debug
#SBATCH -J jit-experts
#SBATCH -o logs/slurm-%j.out
# Exp 3/4: sbatch scripts/run_jit.sh (or: salloc -N 2 -q interactive ... bash scripts/run_jit.sh) [bench_jit.py args]   (STEPS="jit ds_eager ds_compiled" to choose)
cd /global/cfs/cdirs/m5421/eku/spec_ep_worktrees/jit-experts

module load nccl/2.29.2-cu13
export NCCL_NET="AWS Libfabric"
export NCCL_SOCKET_IFNAME=hsn
export NCCL_CROSS_NIC=1
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_MR_CACHE_MONITOR=userfaultfd

export LOGS="logs/jit_${SLURM_JOB_ID}"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29500
python="/dev/shm/spec-EP/bin/python"
mkdir -p "$LOGS"

# one task per node (inside salloc, --ntasks-per-node=1 alone still launched 4 tars per node)
srun -N $SLURM_NNODES -n $SLURM_NNODES --ntasks-per-node=1 bash -c \
  "rm -rf /dev/shm/spec-EP; cp /global/cfs/cdirs/m5421/eku/envs/spec-EP.tar /dev/shm/ && tar -xf /dev/shm/spec-EP.tar -C /dev/shm"
source ~/conda_trick.sh

for step in ${STEPS:-jit ds_eager}; do
  case $step in
    jit)         cmd="scripts/bench_jit.py $*" ;;
    ds_eager)    cmd="scripts/ds_baseline.py" ;;
    ds_compiled) cmd="scripts/ds_baseline.py --compile" ;;
  esac
  echo "=== $step: $cmd"
  srun -N 2 -n 8 --ntasks-per-node=4 $python -u $cmd 2>&1 | grep -v "NCCL INFO" | tee -a "$LOGS/run.log"
done
