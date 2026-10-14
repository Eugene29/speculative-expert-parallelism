"""Process setup shared by every distributed entry point."""

import os
import socket

import deepspeed
import deepspeed.comm as dist
import torch


def init_distributed() -> tuple[int, int]:
    """Initialise torch.distributed under either torchrun or srun and pin this rank to its GPU.

    torchrun exports RANK/LOCAL_RANK/WORLD_SIZE itself. Under srun (the only way to span nodes
    here) they are derived from the Slurm task variables; the launcher must export MASTER_ADDR.
    """
    env = os.environ
    if "RANK" not in env and "SLURM_PROCID" in env:
        env["RANK"] = env["SLURM_PROCID"]
        env["LOCAL_RANK"] = env["SLURM_LOCALID"]
        env["WORLD_SIZE"] = env["SLURM_NTASKS"]
        # Distinct per step so that back-to-back steps of one allocation never collide.
        step = int(env.get("SLURM_STEP_ID", 0)) % 1000
        env.setdefault("MASTER_PORT", str(20000 + (int(env["SLURM_JOB_ID"]) * 7 + step) % 20000))
    if int(env.get("WORLD_SIZE", 1)) > 1 and "MASTER_ADDR" not in env:
        raise RuntimeError("MASTER_ADDR is not set; launch through scripts/slurm/launch.sh or torchrun")
    env.setdefault("MASTER_ADDR", "127.0.0.1")
    env.setdefault("MASTER_PORT", "29500")
    env.setdefault("RANK", "0")
    env.setdefault("WORLD_SIZE", "1")

    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    rank, world_size = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(env.get("LOCAL_RANK", rank)))
    return rank, world_size


def rank_label(rank: int) -> str:
    """Human-readable identity of this rank, used to label rows of the merged trace."""
    return f"rank {rank} @ {socket.gethostname()}:gpu{torch.cuda.current_device()}"
