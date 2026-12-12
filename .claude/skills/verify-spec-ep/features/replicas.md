# Replicas on the layer

A replica is a second copy of an expert on another node. The layer benchmark emulates
replicas by relabeling the routing before any mode runs, and `benchmark.replica_count`
reports on the CPU how many inter-node rows each rule would remove.

## Sub-features

- `replicas-rule` chooses replicas with `--replicas copies|pilots|cover|ring` and `--budget N` per node.
- `replicas-cover` routes each token to the fewest nodes holding its experts (`--cover`).
- `replicas-choose-from` chooses from another recording (`--choose-from DIR`).
- `replicas-count` is the CPU table of pilots and copies left, per budget and rule.

## How to get to it (user POV)

- Add `--replicas RULE --budget N [--cover]` to a layer benchmark command.
- Run `python -m benchmark.replica_count RUN_DIR --nodes N --budgets ... --layers ...`.
- On the cluster: `scripts/jobs/baselines_replicas.sh` in an allocation.

## Driving it with verify.sh

Preconditions: the baseline of [README.md](./README.md).

- **Relabeled layer.** Run `$V layer replicas --replicas pilots --budget 16 --cover --modes plain rbd`.
  `replicas.out` holds the header with `E=288`,
  `inter-node rows per direction: plain 103841 (39.6% of copies), rbd 29064 (3.57x fewer)`,
  a line starting `replicas: 16 per node by rule pilots, chosen from the timed routing, cover routing; E grows to 288`,
  and `checking   rbd against plain: max relative error 9.57e-03`.
- **Fewer rows than without.** Compare with `layer.out` of the same run: plain drops
  from 131353 to 103841 inter-node rows.
- **Count report.** Run `$V counts`. `counts.out` starts with
  `2 nodes, 256 experts, mean of 2 layers, relative to no replicas` and has 8 rows.
  The row `64 oracle pilots source` reads `0.454  0.260   0.454        1.08`.

## Gotchas

- Nothing is loaded: a replica is a new expert id, so `E` grows by nodes x budget.
- `--cover` is a routing flag; `cover` is also a rule name. They are independent.
- `$V counts` needs no GPU and works when doctor fails on GPU memory.
