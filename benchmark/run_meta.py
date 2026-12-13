"""Record what produced a run, so `tools_ai.runs` can describe it later.

A run script calls write_meta once, on rank 0. It saves OUTDIR/meta.json and prints the
same record as one `meta: {...}` line, so a run whose only output is its stdout (a .out
file) carries the record too.

Usage:
    from benchmark.run_meta import write_meta
    if rank == 0:
        write_meta(logs)
"""
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

META_FILE = "meta.json"
META_PREFIX = "meta: "
REPO = Path(__file__).resolve().parent.parent


def git_state() -> tuple[str, bool]:
    """Read the repo's commit and whether tracked files differ from it.

    Returns:
        commit: short hash of HEAD, or "" outside a git checkout.
        dirty: True when tracked files or submodules have uncommitted changes.
    """
    git = lambda *args: subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True
    ).stdout.strip()
    return git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def make_meta() -> dict:
    """Collect the command, code version, allocation and NCCL settings of this process.

    Returns:
        meta: the record that write_meta saves, with JSON-ready values.
    """
    commit, dirty = git_state()
    env = os.environ
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": shlex.join(sys.argv),
        "cwd": os.getcwd(),
        "host": socket.gethostname(),
        "git_commit": commit,
        "git_dirty": dirty,
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "nodes": int(env["SLURM_NNODES"]) if "SLURM_NNODES" in env else None,
        "world_size": int(env.get("WORLD_SIZE", env.get("SLURM_NTASKS", 1))),
        "env": {k: v for k, v in sorted(env.items()) if k.startswith("NCCL_")},
    }


def write_meta(outdir: str | Path | None) -> None:
    """Print this run's record as a `meta:` line and save it as OUTDIR/meta.json.

    With outdir None, the record is only printed.
    """
    meta = make_meta()
    print(META_PREFIX + json.dumps(meta), flush=True)
    if outdir is not None:
        Path(outdir).mkdir(parents=True, exist_ok=True)
        (Path(outdir) / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")
