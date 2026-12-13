---
name: tools-ai
description: Command-line tools for inspecting this repo's saved runs (logs, routing recordings, profiler traces, benchmark outputs). Use before reading files under logs/ by hand, before choosing a recording or trace to feed a benchmark, and before writing a one-off script to inspect run outputs.
---

# tools_ai

The commands live in `tools_ai/bin/` and run from any directory. Reach for a command
first; write a script only for a question no command answers.

## runs

Finds saved runs and describes them. How to read its output and the gotchas:
[commands/runs.md](commands/runs.md).

```
$ tools_ai/bin/runs --help
usage: runs [-h] {list,show} ...

Find and describe saved runs: routing recordings, profiler traces and
benchmark outputs.

positional arguments:
  {list,show}
    list       One line per run, newest first
    show       Describe one directory

options:
  -h, --help   show this help message and exit

$ tools_ai/bin/runs list --help
usage: runs list [-h] [--root ROOT]
                 [--kind {routing,trace,events,nsys,out,meta}]
                 [--since YYYY-MM-DD] [--grep GREP]

options:
  -h, --help            show this help message and exit
  --root ROOT           Directory to search, repeatable (default: the repo's
                        logs/)
  --kind {routing,trace,events,nsys,out,meta}
  --since YYYY-MM-DD
  --grep GREP           Case-insensitive text in the path, mode names or
                        command

$ tools_ai/bin/runs show --help
usage: runs show [-h] path

positional arguments:
  path

options:
  -h, --help  show this help message and exit
```

## profile

Answers questions about torch-profiler traces without opening them. How to read its
output and the gotchas: [commands/profile.md](commands/profile.md).

```
$ tools_ai/bin/profile --help
usage: profile [-h] {overview,window,kernels,compare,ranks} ...

Answer questions about torch-profiler traces without opening them.

positional arguments:
  {overview,window,kernels,compare,ranks}
    overview            Where the forward's time went, per step, and its idle
                        gaps
    window              Every event between two times
    kernels             The kernels that cost the most
    compare             Two traces side by side
    ranks               One mode's traces of every rank

options:
  -h, --help            show this help message and exit

$ tools_ai/bin/profile overview --help
usage: profile overview [-h] [--gaps GAPS] trace

positional arguments:
  trace

options:
  -h, --help   show this help message and exit
  --gaps GAPS  Idle gaps to list (default 5)

$ tools_ai/bin/profile window --help
usage: profile window [-h] --start START --end END [--stream STREAM]
                      [--grep GREP] [--min-ms MIN_MS] [--cpu] [--limit LIMIT]
                      trace

positional arguments:
  trace

options:
  -h, --help       show this help message and exit
  --start START    ms from the forward's start
  --end END
  --stream STREAM  Only this GPU stream
  --grep GREP      Only names that match this regular expression
  --min-ms MIN_MS  Only events at least this long
  --cpu            Also list PyTorch operations and CUDA calls
  --limit LIMIT    Rows to print (default 200)

$ tools_ai/bin/profile kernels --help
usage: profile kernels [-h] [--step STEP] [--top TOP] trace

positional arguments:
  trace

options:
  -h, --help   show this help message and exit
  --step STEP  Only this step path and the steps inside it
  --top TOP

$ tools_ai/bin/profile compare --help
usage: profile compare [-h] a b

positional arguments:
  a
  b

options:
  -h, --help  show this help message and exit

$ tools_ai/bin/profile ranks --help
usage: profile ranks [-h] directory mode

positional arguments:
  directory
  mode

options:
  -h, --help  show this help message and exit
```
