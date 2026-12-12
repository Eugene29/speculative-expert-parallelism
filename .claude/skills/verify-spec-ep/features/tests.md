# Tests

The pytest suite runs each dispatch variant as one process per rank over gloo, all on
GPU 0, and compares every rank's output with a float64 reference computed locally.

## Sub-features

- `tests-smoke` is the one RBD layout for development: `2_nodes`.
- `tests-full` is every file under `tests/`: all layouts, pilot rules, placements and the event clock.

## How to get to it (user POV)

- `python -m pytest tests/test_rbd.py -m smoke` during development.
- `python -m pytest tests/` before a commit.

## Driving it with verify.sh

Preconditions: the baseline of [README.md](./README.md).

- **Smoke.** Run `$V tests`. `tests.out` has
  `tests/test_rbd.py::test_rbd_matches_local_reference[2_nodes] PASSED` and ends
  `1 passed, 3 deselected`. It takes about 25 seconds.
- **Full suite.** Run `$V tests tests/` only when the change is ready to commit
  (the repo's `CLAUDE.md` rule). Every line is `PASSED` and the summary has no `failed`.
- **One file.** Run `$V tests tests/test_replicas.py`.

## Gotchas

- The tests use the login GPU. They are not CPU tests, so run them one at a time with
  the other GPU drives.
- `$V tests` names its proof `tests`. A second `tests` drive in one run overwrites the
  first; copy `tests.out` aside or use `$V run tests_full $PY -m pytest tests/ -v`.
- The full suite was not run when this map was written.
