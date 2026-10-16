#!/bin/bash
#SBATCH -A m5421_g -C gpu -q regular -t 01:00:00 --gpus-per-node 4 --ntasks-per-node 4
#SBATCH -o logs/slurm-%j.out
# Usage: sbatch -N 1 scripts/run_exp1.sh configs/qwen_ep4.json
#        sbatch -N 2 scripts/run_exp1.sh configs/qwen_ep8.json
cd /global/cfs/cdirs/m5421/eku/spec_ep_worktrees/measure
module load nccl/2.29.2-cu13
export NCCL_NET="AWS Libfabric" NCCL_SOCKET_IFNAME=hsn NCCL_CROSS_NIC=1
export FI_CXI_DISABLE_HOST_REGISTER=1 FI_MR_CACHE_MONITOR=userfaultfd
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1) MASTER_PORT=29500
python="/dev/shm/spec-EP/bin/python"
srun -N $SLURM_NNODES -n $SLURM_NNODES --ntasks-per-node=1 bash -c "rm -rf /dev/shm/spec-EP /dev/shm/spec-EP.tar; cp /global/cfs/cdirs/m5421/eku/envs/spec-EP.tar /dev/shm/ && tar -xf /dev/shm/spec-EP.tar -C /dev/shm && echo env-ok \$(hostname)"
source ~/conda_trick.sh
export DS_CONFIG=$1
for c in 0 1; do for s in 4096 1024; do
  export COMPILE=$c SEQ_LEN=$s LOGS="logs/exp1_${SLURM_JOB_ID}_N${SLURM_NNODES}_c${c}_s${s}"
  mkdir -p $LOGS/profile
  srun --ntasks-per-node=4 $python -u scripts/ds_moe.py > $LOGS/run.log 2>&1
  grep -E "analytic|TFLOPS|Error" $LOGS/run.log | head -5
done; done
