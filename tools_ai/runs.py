"""Find and describe saved runs: routing recordings, profiler traces and benchmark outputs.

A run is a directory that directly holds at least one known artifact:
    routing: experts_rank{r}.pt (and history_rank{r}.pt), [layers, tokens, k] expert ids.
    trace: {mode}_rank{r}.json, one profiler trace per mode and rank.
    events: the same names inside an events/ directory (ds_moe.py --profile events).
    nsys: *.nsys-rep reports and their *.sqlite exports.
    out: *.out, the stdout of a benchmark or job.
    meta: meta.json, which benchmark/run_meta.py writes. Runs from before 2026-12-12 have
        none and are described from file names alone; a .out file may still carry the
        record as a `meta:` line.

Usage:
    tools_ai/bin/runs list
    tools_ai/bin/runs list --kind routing --since 2026-11-20 --grep qwen
    tools_ai/bin/runs list --root /pscratch/sd/e/eku/spec_ep/results
    tools_ai/bin/runs show logs/2026_oct/2026-10-16_14-07-50
"""
import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import NamedTuple

from benchmark.run_meta import META_FILE, META_PREFIX, REPO

KINDS = ("routing", "trace", "events", "nsys", "out", "meta")
RANK_FILE = re.compile(r"^(?P<name>.+)_rank(?P<rank>\d+)\.(?P<ext>json|pt)$")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
ROUTING_NAMES = ("experts", "history")
MAX_MODES_SHOWN = 6


class Run(NamedTuple):
    """One directory of saved artifacts, as read from its file names and meta.json."""

    path: Path
    date: str
    kinds: list[str]
    ranks: int
    modes: list[str]
    size_mb: float
    meta: dict | None


def read_run(path: Path) -> Run | None:
    """Classify the files directly inside path.

    Returns:
        run: the run, or None when path holds no known artifact.
    """
    files = sorted((e for e in os.scandir(path) if e.is_file()), key=lambda e: e.name)
    kinds, ranks, modes = set(), set(), set()
    for f in files:
        m = RANK_FILE.match(f.name)
        if m and m["ext"] == "pt" and m["name"] in ROUTING_NAMES:
            kinds.add("routing")
            ranks.add(int(m["rank"]))
        elif m and m["ext"] == "json":
            kinds.add("events" if path.name == "events" else "trace")
            ranks.add(int(m["rank"]))
            modes.add(m["name"])
        elif f.name.endswith((".nsys-rep", ".sqlite")):
            kinds.add("nsys")
        elif f.name.endswith(".out"):
            kinds.add("out")
        elif f.name == META_FILE:
            kinds.add("meta")
    if not kinds:
        return None

    meta = json.loads((path / META_FILE).read_text()) if "meta" in kinds else None
    dates = DATE.findall(str(path))
    if meta:
        date = meta["time"][:10]
    elif dates:
        date = dates[-1]
    else:
        date = time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime))
    return Run(
        path=path,
        date=date,
        kinds=[k for k in KINDS if k in kinds],
        ranks=len(ranks),
        modes=sorted(modes),
        size_mb=sum(f.stat().st_size for f in files) / 1e6,
        meta=meta,
    )


def scan(roots: list[Path]) -> list[Run]:
    """Find every run under the roots, skipping hidden and cache directories.

    Returns:
        runs: newest first, then by path.
    """
    runs = []
    for root in roots:
        for dirpath, dirnames, _ in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith((".", "__"))]
            run = read_run(Path(dirpath))
            if run:
                runs.append(run)
    return sorted(runs, key=lambda r: (r.date, str(r.path)), reverse=True)


def routing_shape(path: Path) -> tuple[int, int, int, int]:
    """Read the shape of rank 0's recording without loading the others.

    Returns:
        layers: MoE layers recorded.
        tokens: tokens per rank.
        k: experts chosen per token.
        top_id: largest expert id seen, a lower bound on experts - 1.
    """
    import torch  # only routing needs it, and it takes seconds to import

    route = torch.load(path / "experts_rank0.pt", map_location="cpu", mmap=True, weights_only=True)
    layers, tokens, k = route.shape
    return layers, tokens, k, int(route.max())


def out_meta(path: Path) -> dict | None:
    """Find the `meta:` line among the first lines of a .out file.

    Returns:
        meta: the record, or None when the file has none.
    """
    with open(path, errors="replace") as f:
        for _, line in zip(range(200), f):
            if line.startswith(META_PREFIX):
                return json.loads(line[len(META_PREFIX):])
    return None


def show_path(path: Path) -> str:
    """Return path relative to the working directory when it lies under it."""
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def summary_line(run: Run) -> str:
    """Return the one-line description that `list` prints for a run."""
    parts = [run.date, show_path(run.path), "+".join(run.kinds)]
    if run.ranks:
        parts.append(f"{run.ranks} ranks")
    if "routing" in run.kinds and (run.path / "experts_rank0.pt").exists():
        layers, tokens, k, _ = routing_shape(run.path)
        parts.append(f"{layers} layers x {tokens} tok x top{k}")
    if run.modes:
        more = len(run.modes) - MAX_MODES_SHOWN
        parts.append(" ".join(run.modes[:MAX_MODES_SHOWN]) + (f" +{more} more" if more > 0 else ""))
    parts.append(f"{run.size_mb:.0f} MB" if run.size_mb >= 1 else f"{run.size_mb * 1e3:.0f} KB")
    return "  ".join(parts)


def describe(path: Path) -> str:
    """Describe one directory: its record, what it holds, and the runs below it.

    Returns:
        text: a few lines per artifact kind, ready to print.
    """
    run = read_run(path)
    lines = [summary_line(run) if run else f"{show_path(path)}: no artifacts directly inside"]
    if run and run.meta:
        lines.append("meta:")
        lines += [f"  {k}: {v}" for k, v in run.meta.items() if v not in (None, {}, "")]
    if run and "routing" in run.kinds and (path / "experts_rank0.pt").exists():
        layers, tokens, k, top_id = routing_shape(path)
        lines.append(f"routing: {run.ranks} ranks, {layers} layers, {tokens} tokens per rank, "
                     f"top {k}, expert ids up to {top_id}")
        if (path / "batches.txt").exists():
            lines.append(f"  batches: {(path / 'batches.txt').read_text().strip()}")
    if run and run.modes:
        lines.append(f"{'events' if 'events' in run.kinds else 'traces'}:")
        for mode in run.modes:
            files = sorted(path.glob(f"{glob_escape(mode)}_rank*.json"))
            ranks = sorted(int(RANK_FILE.match(f.name)["rank"]) for f in files)
            lines.append(f"  {mode}: ranks {ranks}, {files[0].stat().st_size / 1e6:.1f} MB per rank")
    if run and "out" in run.kinds:
        lines.append("outputs:")
        for f in sorted(path.glob("*.out")):
            meta = out_meta(f)
            note = meta["command"] if meta else first_line(f)
            lines.append(f"  {f.name} ({f.stat().st_size / 1e3:.0f} KB): {note}")
    below = [r for r in scan([path]) if r.path != path]
    if below:
        lines.append(f"runs below ({len(below)}):")
        lines += [f"  {summary_line(r)}" for r in below]
    return "\n".join(lines)


def glob_escape(name: str) -> str:
    """Escape glob characters in a mode name such as xmoe:capacity_factor=1."""
    return re.sub(r"([*?\[])", r"[\1]", name)


def first_line(path: Path, width: int = 100) -> str:
    """Return the first non-blank line of a text file, cut to width."""
    with open(path, errors="replace") as f:
        for line in f:
            if line.strip():
                return line.strip()[:width]
    return "(empty)"


def matches(run: Run, kind: str | None, since: str | None, grep: str | None) -> bool:
    """Say whether a run passes the list filters."""
    text = " ".join([str(run.path), *run.modes, (run.meta or {}).get("command", "")]).lower()
    return ((kind is None or kind in run.kinds)
            and (since is None or run.date >= since)
            and (grep is None or grep.lower() in text))


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and print the list or the description."""
    parser = argparse.ArgumentParser(prog="runs", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="One line per run, newest first")
    ls.add_argument("--root", type=Path, action="append",
                    help="Directory to search, repeatable (default: the repo's logs/)")
    ls.add_argument("--kind", choices=KINDS)
    ls.add_argument("--since", metavar="YYYY-MM-DD")
    ls.add_argument("--grep", help="Case-insensitive text in the path, mode names or command")
    show = sub.add_parser("show", help="Describe one directory")
    show.add_argument("path", type=Path)
    args = parser.parse_args(argv)

    if args.command == "show":
        print(describe(args.path))
        return
    runs = [r for r in scan(args.root or [REPO / "logs"]) if matches(r, args.kind, args.since, args.grep)]
    for run in runs:
        print(summary_line(run))
    print(f"{len(runs)} runs")


if __name__ == "__main__":
    main()
