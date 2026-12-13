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
