#!/bin/bash
# Drive spec-EP on a Perlmutter login node and keep the proof.
#
# Every drive writes NAME.cmd (the command), NAME.out (stdout and stderr) and NAME.exit
# (the exit code) under $EVID, which defaults to logs/verify/$RUN_ID. logs/ is ignored
# by git. Drives start in their own process group, recorded in $EVID/.pgids, so
# cleanup kills only what this run started.
#
# Usage:
#   export RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)   # once per verification run
#   .claude/skills/verify-spec-ep/verify.sh doctor
#   .claude/skills/verify-spec-ep/verify.sh tests [PYTEST_ARGS...]      # default: the smoke test
#   .claude/skills/verify-spec-ep/verify.sh layer [NAME] [COMBINE_DISPATCH_ARGS...]
#   .claude/skills/verify-spec-ep/verify.sh counts [REPLICA_COUNT_ARGS...]
#   .claude/skills/verify-spec-ep/verify.sh model [NAME] [DS_MOE_ARGS...]
#   .claude/skills/verify-spec-ep/verify.sh run NAME COMMAND...         # any other command
#   .claude/skills/verify-spec-ep/verify.sh cleanup
set -u
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)
cd "$REPO"
PY=/global/cfs/cdirs/m5421/eku/envs/spec-EP/bin/python
RECORDING=logs/2026_oct/2026-10-16_14-07-50   # 8 ranks of Qwen3.6-35B-A3B routing
TINY=/pscratch/sd/e/eku/spec_ep/models/tiny_qwen
RUN_ID=${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}
EVID=${EVID:-logs/verify/$RUN_ID}
mkdir -p "$EVID"
export PYTHONPATH="$REPO" TRITON_CACHE_DIR=/tmp/triton_$USER USE_NVRTC=1

# drive NAME SECONDS COMMAND...: run one command with a time limit and keep its proof.
drive() {
  local name=$1 limit=$2; shift 2
  printf '%q ' "$@" > "$EVID/$name.cmd"; echo >> "$EVID/$name.cmd"
  setsid timeout "$limit" "$@" > "$EVID/$name.out" 2>&1 &
  local pid=$!
  echo "$pid" >> "$EVID/.pgids"
  wait "$pid"; local code=$?
  echo "$code" > "$EVID/$name.exit"
  echo "== $name: exit $code, proof in $EVID/$name.{cmd,out,exit}"
  tail -n "${TAIL:-25}" "$EVID/$name.out"
  return $code
}

doctor() {
  local bad=0
  check() { if eval "$2" > /dev/null 2>&1; then echo "ok    $1"; else echo "FAIL  $1"; bad=1; fi; }
  echo "repo  $REPO @ $(git rev-parse --short HEAD) ($(git status --short -- spec_ep benchmark scripts tests | wc -l) uncommitted files in spec_ep benchmark scripts tests)"
  check "login node (no SLURM job; drives here share one GPU)" '[ -z "${SLURM_JOB_ID:-}" ]'
  check "env python at $PY" '[ -x $PY ]'
  check "spec_ep imports from this checkout's spec_ep/" \
    '[ "$($PY -c "import spec_ep.rbd as m; print(m.__file__)")" = "$REPO/spec_ep/rbd.py" ]'
  check "one visible GPU with CUDA" '$PY -c "import torch; assert torch.cuda.device_count() == 1"'
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  check "GPU has 8 GiB free for the model drive (has ${free:-?} MiB; other users share it)" '[ "${free:-0}" -ge 8192 ]'
  check "recorded routing at $RECORDING" '[ -f $RECORDING/experts_rank7.pt ]'
  check "tiny checkpoint at $TINY (model drive only)" '[ -f $TINY/config.json ]'
  check "no drive of this run still alive" '! alive'
  return $bad
}

# alive: true when a process group this run started still has a process.
alive() {
  [ -f "$EVID/.pgids" ] || return 1
  local g; for g in $(cat "$EVID/.pgids"); do pgrep -g "$g" > /dev/null && return 0; done
  return 1
}

cleanup() {
  if [ -f "$EVID/.pgids" ]; then
    local g; for g in $(cat "$EVID/.pgids"); do
      pgrep -g "$g" > /dev/null && { echo "killing process group $g"; kill -TERM -- "-$g"; }
    done
    rm "$EVID/.pgids"
  fi
  rm -rf "$EVID/scratch"
  echo "proof kept in $EVID:"; ls "$EVID"
}

cmd=${1:-}; shift || true
case "$cmd" in
  doctor) doctor ;;
  tests)
    [ $# -eq 0 ] && set -- tests/test_rbd.py -m smoke
    drive tests 600 $PY -m pytest "$@" -v ;;
  layer)
    name=layer; [[ ${1:-} =~ ^[a-z0-9_]+$ ]] && { name=$1; shift; }
    [ $# -eq 0 ] && set -- --modes plain plain_fused rbd two_lane
    drive "$name" 300 $PY scripts/login_dry_run.py benchmark.all2all.combine_dispatch \
      $RECORDING 0 --hidden 256 --gpus-per-node 2 --repeats 2 "$@" ;;
  counts)
    [ $# -eq 0 ] && set -- --nodes 2 --budgets 16 64 --layers 0 4
    drive counts 300 $PY -m benchmark.replica_count $RECORDING "$@" ;;
  model)
    name=model; [[ ${1:-} =~ ^[a-z0-9_]+$ ]] && { name=$1; shift; }
    [ $# -eq 0 ] && set -- --modes autoep rbd two_lane
    LOGS=$EVID/$name drive "$name" 900 $PY scripts/login_dry_run.py scripts/ds_moe.py \
      --model $TINY --config-pth configs/qwen_ep4.json --gpus-per-node 2 --seq-len 512 \
      --dtype float32 --profile events --repeats 1 "$@" ;;
  run) name=$1; shift; drive "$name" "${LIMIT:-600}" "$@" ;;
  cleanup) cleanup ;;
  *) sed -n '2,17p' "$0"; exit 2 ;;
esac
