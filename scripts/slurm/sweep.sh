#!/bin/bash
# Run several bench_ep.py configurations back to back inside one allocation.
#
#   SLURM_JOB_ID=<job> scripts/slurm/sweep.sh <nodes> <ep-size> <name> "<bench args>" ["<bench args>" ...]
#
# Each quoted argument string is one launch; logs go to $SPECEP_OUT/logs/<name>_<i>.log and
# <name>.done is written when the whole sweep has finished. Set SPECEP_AFTER=<other name> to
# queue this sweep behind another one in the same allocation.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${SPECEP_OUT:-$PSCRATCH/spec_ep}
NODES=$1
EP_SIZE=$2
NAME=$3
shift 3

mkdir -p "$OUT/logs"
if [ -n "$SPECEP_AFTER" ]; then
    until [ -f "$OUT/logs/$SPECEP_AFTER.done" ]; do sleep 5; done
fi
i=0
for run_args in "$@"; do
    # shellcheck disable=SC2086  # run_args is a deliberate word list
    "$ROOT/scripts/slurm/launch.sh" "$NODES" 4 scripts/bench_ep.py \
        --model-path "$OUT/models/Qwen3.6-35B-A3B" --ep-config configs/qwen_ep.json --ep-size "$EP_SIZE" \
        --cache-popularity "$OUT/results/forward_ep4_w4_b16/expert_popularity.npy" \
        --new-tokens 128 --num-batches 4 --seq-len 512 --repeats 3 --profile-steps 8 \
        --out-dir "$OUT/results" $run_args > "$OUT/logs/${NAME}_$i.log" 2>&1
    i=$((i + 1))
done
date > "$OUT/logs/$NAME.done"
