"""Tests for the run finder (tools_ai/runs.py) and the run record (benchmark/run_meta.py).

Builds a small logs/ tree with one run of each kind, old runs without meta.json and a
new one with it, then checks what `list` and `show` report. CPU only.

Usage:
    python -m pytest tests/test_runs.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmark.run_meta import META_PREFIX, write_meta
from tools_ai.runs import main, scan

COMMAND = Path(__file__).resolve().parent.parent / "tools_ai" / "bin" / "runs"


@pytest.fixture
def logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a logs/ tree: routing, traces with events, a .out with a meta line, a new run."""
    root = tmp_path / "logs"
    routing = root / "2026_oct" / "2026-10-16_14-07-50"
    routing.mkdir(parents=True)
    for r in range(2):
        torch.save(torch.randint(0, 7, (3, 5, 2), dtype=torch.int16), routing / f"experts_rank{r}.pt")
    (routing / "batches.txt").write_text("0 40\n")

    traces = root / "2026-11-22_exp" / "2n" / "model" / "traces"
    traces.mkdir(parents=True)
    for mode in ("plain", "rbd", "xmoe:capacity_factor=1"):
        for r in range(2):
            (traces / f"{mode}_rank{r}.json").write_text('{"traceEvents": []}')
    events = traces.parent / "events"
    events.mkdir()
    (events / "plain_rank0.json").write_text("{}")

    bench = root / "2026-11-21_exp"
    bench.mkdir()
    monkeypatch.setattr(sys, "argv", ["combine_dispatch.py", "--modes", "plain", "rbd"])
    record = json.dumps({"time": "2026-11-21T10:00:00", "command": "combine_dispatch.py --modes plain rbd"})
    (bench / "layer.out").write_text(f"{META_PREFIX}{record}\nplain: median 1.0 ms\n")
    (bench / "hot.out").write_text("\n16 hot experts carry 19.4%\n")

    (root / "notes").mkdir()
    (root / "notes" / "todo.txt").write_text("not a run")

    monkeypatch.setenv("NCCL_NCHANNELS_PER_NET_PEER", "8")
    monkeypatch.setenv("SLURM_NNODES", "2")
    monkeypatch.setattr(sys, "argv", ["scripts/ds_moe.py", "--modes", "plain"])
    new = root / "new_run"
    write_meta(new)
    (new / "plain_rank0.json").write_text("{}")
    return root


def by_name(root: Path) -> dict[str, object]:
    """Index the scanned runs by their path below root."""
    return {str(run.path.relative_to(root)): run for run in scan([root])}


def test_scan_classifies_every_kind(logs: Path) -> None:
    runs = by_name(logs)
    assert set(runs) == {
        "2026_oct/2026-10-16_14-07-50", "2026-11-22_exp/2n/model/traces",
        "2026-11-22_exp/2n/model/events", "2026-11-21_exp", "new_run",
    }
    routing = runs["2026_oct/2026-10-16_14-07-50"]
    assert (routing.kinds, routing.ranks, routing.date) == (["routing"], 2, "2026-10-16")
    traces = runs["2026-11-22_exp/2n/model/traces"]
    assert traces.kinds == ["trace"] and traces.ranks == 2
    assert traces.modes == ["plain", "rbd", "xmoe:capacity_factor=1"]
    assert runs["2026-11-22_exp/2n/model/events"].kinds == ["events"]
    assert runs["2026-11-21_exp"].kinds == ["out"]


def test_meta_json_is_read_and_dates_the_run(logs: Path) -> None:
    run = by_name(logs)["new_run"]
    assert run.kinds == ["trace", "meta"]
    assert run.meta["command"] == "scripts/ds_moe.py --modes plain"
    assert run.meta["nodes"] == 2
    assert run.meta["env"]["NCCL_NCHANNELS_PER_NET_PEER"] == "8"
    assert run.meta["git_commit"]
    assert run.date == run.meta["time"][:10]


def test_write_meta_prints_the_same_record(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    write_meta(tmp_path)
    printed = capsys.readouterr().out.strip()
    assert printed.startswith(META_PREFIX)
    assert json.loads(printed[len(META_PREFIX):]) == json.loads((tmp_path / "meta.json").read_text())


def test_list_filters(logs: Path, capsys: pytest.CaptureFixture) -> None:
    main(["list", "--root", str(logs), "--kind", "routing"])
    out = capsys.readouterr().out
    assert "2026-10-16_14-07-50" in out and "3 layers x 5 tok x top2" in out
    assert out.strip().endswith("1 runs")

    main(["list", "--root", str(logs), "--since", "2026-11-22", "--grep", "XMOE"])
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and "2n/model/traces" in out[0]


def test_show_describes_routing(logs: Path, capsys: pytest.CaptureFixture) -> None:
    main(["show", str(logs / "2026_oct" / "2026-10-16_14-07-50")])
    out = capsys.readouterr().out
    assert "routing: 2 ranks, 3 layers, 5 tokens per rank, top 2" in out
    assert "batches: 0 40" in out


def test_show_describes_traces_and_outputs(logs: Path, capsys: pytest.CaptureFixture) -> None:
    main(["show", str(logs / "2026-11-22_exp" / "2n" / "model" / "traces")])
    out = capsys.readouterr().out
    assert "xmoe:capacity_factor=1: ranks [0, 1]" in out

    main(["show", str(logs / "2026-11-21_exp")])
    out = capsys.readouterr().out
    assert "layer.out" in out and "combine_dispatch.py --modes plain rbd" in out
    assert "hot.out" in out and "16 hot experts carry 19.4%" in out


def test_show_on_a_parent_lists_the_runs_below(logs: Path, capsys: pytest.CaptureFixture) -> None:
    main(["show", str(logs / "2026-11-22_exp")])
    out = capsys.readouterr().out
    assert "no artifacts directly inside" in out
    assert "runs below (2):" in out


def test_command_runs_from_another_directory(logs: Path, tmp_path: Path) -> None:
    done = subprocess.run(
        [COMMAND, "list", "--root", logs, "--kind", "meta"],
        cwd=tmp_path, env={"PY": sys.executable, "PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "new_run" in done.stdout and done.stdout.strip().endswith("1 runs")
