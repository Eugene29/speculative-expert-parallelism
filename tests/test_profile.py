"""Tests for the trace reader (tools_ai/trace.py) and the profile command (tools_ai/profile.py).

Builds a 100 ms forward by hand, in the torch-profiler JSON format, where every number
is known:
    m/plan     0 to 20   one 2 ms kernel, then the CPU sits in aten::sort: CPU-limited.
    m/dispatch 20 to 60  a 28 ms NCCL kernel on stream 9 inside nccl:all_to_all, and a
                         13.8 ms pack kernel on stream 7 that hides 10 ms of it.
    m/experts  60 to 100 four 9 ms gemm kernels launched at once, run back to back, so
                         they queue: GPU-limited. Then a 0.5 ms memcpy.
One more kernel runs before the forward and must not count. CPU only.

Usage:
    python -m pytest tests/test_profile.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools_ai.profile import idle_gaps, main, step_rows, summarize
from tools_ai.trace import Cover, load_trace

COMMAND = Path(__file__).resolve().parent.parent / "tools_ai" / "bin" / "profile"
BASE_US, CPU_THREAD = 5_000_000, 100


def event(cat: str, name: str, start_ms: float, dur_ms: float, tid: int, **args: int) -> dict:
    """Make one complete event the way torch.profiler writes it."""
    return {"ph": "X", "cat": cat, "name": name, "pid": 1, "tid": tid,
            "ts": BASE_US + start_ms * 1e3, "dur": dur_ms * 1e3, "args": args}


def launch_and_run(
    correlation: int,
    name: str,
    launch_ms: float,
    start_ms: float,
    dur_ms: float,
    stream: int = 7,
    cat: str = "kernel",
    call_ms: float = 0.05,
) -> list[dict]:
    """Make a CUDA call on the CPU thread and the GPU event it launches."""
    return [
        event("cuda_runtime", "cudaLaunchKernel", launch_ms, call_ms, CPU_THREAD, correlation=correlation),
        event(cat, name, start_ms, dur_ms, stream, correlation=correlation, stream=stream,
              **{"External id": correlation}),
    ]


def write_trace(path: Path, gemm_ms: float = 9.0) -> Path:
    """Write the hand-made forward, with the four gemm kernels gemm_ms long each."""
    label = lambda name, start, dur: event("user_annotation", name, start, dur, CPU_THREAD)
    events = [
        label("forward", 0, 100), label("m/plan", 0, 20), label("m/dispatch", 20, 40),
        label("nccl:all_to_all", 25, 30), label("m/experts", 60, 40),
        event("cpu_op", "aten::sort", 0.9, 15, CPU_THREAD, **{"External id": 1}),
        *launch_and_run(9, "void barrier_kernel(int)", -5.1, -5, 1),
        *launch_and_run(1, "void at::native::sort_kernel<int>(int)", 1.0, 2, 2),
        *launch_and_run(2, "ncclDevKernel_SendRecv(args)", 25.0, 26, 28, stream=9),
        *launch_and_run(3, "pack_kernel", 22.0, 22.2, 13.8),
        *[launch_and_run(4 + i, "gemm", 60 + 0.1 * i, 61 + gemm_ms * i, gemm_ms) for i in range(4)],
        *launch_and_run(8, "Memcpy DtoH (Device -> Pinned)", 97.4, 97.5, 0.5, cat="gpu_memcpy", call_ms=0.7),
    ]
    flat = [e for item in events for e in (item if isinstance(item, list) else [item])]
    path.write_text(json.dumps({"traceEvents": flat}))
    return path


@pytest.fixture
def trace_file(tmp_path: Path) -> Path:
    return write_trace(tmp_path / "m_rank0.json")


def test_cover_merges_and_measures() -> None:
    cover = Cover([(0, 2), (1, 3), (5, 6)])
    assert cover.total() == 4
    assert cover.within(2, 5.5) == 1.5
    assert cover.gaps(-1, 7) == [(-1, 0), (3, 5), (6, 7)]
    assert cover.overlap(Cover([(2.5, 5.5)])) == 1.0


def test_events_get_their_step_kind_and_queue(trace_file: Path) -> None:
    trace = load_trace(trace_file)
    assert trace.wall_ms == pytest.approx(100)
    by_name = {e.name: e for e in trace.gpu}
    sort, nccl, pack = by_name["sort_kernel<int>(int)"], by_name["ncclDevKernel_SendRecv(args)"], by_name["pack_kernel"]
    assert (sort.step, sort.kind, sort.op) == ("m/plan", "compute", "aten::sort")
    assert (nccl.step, nccl.kind, nccl.stream) == ("m/dispatch > nccl:all_to_all", "comm", 9)
    assert pack.step == "m/dispatch"
    assert by_name["Memcpy DtoH (Device -> Pinned)"].kind == "copy"
    assert by_name["Memcpy DtoH (Device -> Pinned)"].queue_ms == 0  # it runs inside its own call
    gemms = [e for e in trace.gpu if e.name == "gemm"]
    assert [e.queue_ms for e in gemms] == pytest.approx([0.95, 9.85, 18.75, 27.65])


def test_summary_splits_the_forward(trace_file: Path) -> None:
    s = summarize(load_trace(trace_file))
    assert s.busy_ms == pytest.approx(70.3)
    assert s.compute_ms == pytest.approx(51.8)
    assert (s.comm_ms, s.hidden_ms, s.copy_ms) == pytest.approx((28, 10, 0.5))
    assert (s.events, s.streams) == (8, 2)  # the kernel before the forward is left out


def test_step_rows_say_what_limits_each_step(trace_file: Path) -> None:
    rows = {r.path: r for r in step_rows(load_trace(trace_file))}
    plan, dispatch, experts = rows["m/plan"], rows["m/dispatch"], rows["m/experts"]
    assert (plan.wall_ms, plan.gpu_ms, plan.idle_ms, plan.limit) == pytest.approx((20, 2, 18, "CPU"))
    assert (dispatch.gpu_ms, dispatch.comm_ms, dispatch.limit) == pytest.approx((31.8, 28, "comm"))
    assert rows["m/dispatch > nccl:all_to_all"].gpu_ms == pytest.approx(28)
    assert (experts.gpu_ms, experts.compute_ms, experts.idle_ms) == pytest.approx((36.5, 36, 3.5))
    assert experts.queue_ms == pytest.approx(11.44) and experts.limit == "GPU"
    assert sum(r.gpu_ms for r in (plan, dispatch, experts)) == pytest.approx(70.3)


def test_idle_gaps_name_the_step_and_the_cpu_work(trace_file: Path) -> None:
    longest, second = idle_gaps(load_trace(trace_file), top=2)
    assert (longest.start_ms, longest.end_ms) == pytest.approx((4, 22.2))
    assert (longest.step, longest.cpu) == ("m/plan", "aten::sort")
    assert (second.start_ms, second.end_ms, second.step) == pytest.approx((54, 61, "m/dispatch"))


def test_overview_prints_totals_steps_and_gaps(trace_file: Path, capsys: pytest.CaptureFixture) -> None:
    main(["overview", str(trace_file)])
    out = capsys.readouterr().out
    assert "forward 100.00 ms | GPU busy 70.30 (70%) | idle 29.70 (30%)" in out
    assert "comm 28.00 (hidden 10.00, exposed 18.00)" in out
    assert "  nccl:all_to_all" in out  # indented under m/dispatch
    assert "4.00 to     22.20  (18.20 ms)  step m/plan, CPU in aten::sort" in out


def test_window_lists_events_in_time_order(trace_file: Path, capsys: pytest.CaptureFixture) -> None:
    main(["window", str(trace_file), "--start", "60", "--end", "75"])
    out = capsys.readouterr().out
    assert "60.00 to 75.00 ms (15.00): GPU busy 14.00, idle 1.00 | 2 GPU events" in out
    assert "m/experts" in out and out.count("gemm") == 2 and "cudaLaunchKernel" not in out

    main(["window", str(trace_file), "--start", "60", "--end", "75", "--cpu", "--grep", "launch"])
    out = capsys.readouterr().out
    assert out.count("cudaLaunchKernel") == 4 and "gemm" not in out

    main(["window", str(trace_file), "--start", "0", "--end", "100", "--limit", "3"])
    assert "5 more rows" in capsys.readouterr().out


def test_kernels_ranks_by_total_time(trace_file: Path, capsys: pytest.CaptureFixture) -> None:
    main(["kernels", str(trace_file)])
    rows = capsys.readouterr().out.splitlines()
    assert rows[4].split()[:4] == ["36.00", "45%", "4", "9.000"] and "gemm  [m/experts]" in rows[4]
    assert "ncclDevKernel_SendRecv(args)  [m/dispatch > nccl:all_to_all]" in rows[5]

    main(["kernels", str(trace_file), "--step", "m/dispatch"])
    out = capsys.readouterr().out
    assert "2 GPU events, 2 names, 41.80 ms" in out and "gemm" not in out


def test_compare_shows_what_changed(trace_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    faster = write_trace(tmp_path / "faster.json", gemm_ms=4.5)
    main(["compare", str(trace_file), str(faster)])
    out = capsys.readouterr().out
    assert any(line.split() == ["compute", "51.80", "33.80", "-18.00"] for line in out.splitlines())
    assert any(line.split() == ["m/experts", "36.50", "18.50", "-18.00"] for line in out.splitlines())
    assert any(line.split() == ["gemm", "36.00", "18.00", "-18.00"] for line in out.splitlines())


def test_ranks_finds_the_slow_rank(trace_file: Path, capsys: pytest.CaptureFixture) -> None:
    write_trace(trace_file.parent / "m_rank1.json", gemm_ms=4.5)
    main(["ranks", str(trace_file.parent), "m"])
    out = capsys.readouterr().out
    assert "ranks [0, 1]" in out
    assert any(line.split() == ["m/experts", "18.50", "36.50", "18.00", "0"] for line in out.splitlines())


def test_command_runs_from_another_directory(trace_file: Path, tmp_path: Path) -> None:
    done = subprocess.run([COMMAND, "overview", trace_file], cwd=tmp_path, capture_output=True, text=True,
                          env={"PY": sys.executable, "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr
    assert "forward 100.00 ms" in done.stdout
