#!/bin/bash
#SBATCH -A m5421_g -C gpu -q regular -t 01:00:00 -N 1 --gpus-per-node 4
#SBATCH -o logs/slurm-%j.out
cd /global/cfs/cdirs/m5421/eku/spec_ep_worktrees/measure
rm -rf /dev/shm/spec-EP; cp /global/cfs/cdirs/m5421/eku/envs/spec-EP.tar /dev/shm/ && tar -xf /dev/shm/spec-EP.tar -C /dev/shm && echo env-ok
source ~/conda_trick.sh
export OUT=logs/exp2_${SLURM_JOB_ID}
/dev/shm/spec-EP/bin/python -u scripts/predict_acc.py
