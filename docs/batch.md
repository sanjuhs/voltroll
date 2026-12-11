# Concurrent replay on one private worker

Run `python -m voltroll.batch` in the same private Linux environment as `python -m voltroll grade`. It needs the private grader on the Python import path, the PDK and all tools configured. The public package contains no private submissions. **Use trusted archived compilers only.** Each grade runs as a subprocess with the worker's permissions. The scheduler provides no sandbox, network isolation or resource containment. Keep the manifest, work directories, logs and caches private.

## First run

Prepare a UTF-8 JSONL file. Replace these example task IDs and directories with your own. Paths may be absolute or relative to the manifest file. The caller supplies any task-specific runtime data through the private grader.

```jsonl
{"task_id":"example_rom","submission_dir":"archive/rom-a"}
{"task_id":"example_rom","submission_dir":"archive/rom-b"}
```

```sh
umask 077
python -m voltroll.batch manifest.jsonl --out runs/baseline \
  --jobs 2 --slots 4 --engine ngspice
```

Each nonblank line gets its own one-based job number, even for duplicate entries. Use a new or empty output directory outside the submissions. The scheduler validates every row and directory before launching. It starts the next job as soon as a worker becomes free.

- `--jobs` limits simultaneous grader processes. Physical checks and compiler subprocesses can run in parallel inside each grade.
- `--slots` is the total number of simultaneous wrapped solver calls across this batch. All jobs share one file-lock directory under the output. Separate batches have independent limits. The slot count does not bound physical-check concurrency or reserve RAM.
- `--engine` defaults to `ngspice`. Use `xyce` for a separate comparison. Each solver uses the grade adapter's single-thread or single-rank configuration.
- `--speculative-mc` opts into overlapping eligible SRAM Monte Carlo work with PVT. Budget the extra work when an earlier gate fails.
- `--cache DIR --runtime-id HEX` opts into stage reuse. Supply a 64-character lowercase SHA-256 digest covering the entire immutable runtime, including the grader, PDK and all its includes, tools, flags and environment. Keep cold-cache and warm-cache measurements separate.
- `--plugin /absolute/path/to/plugin.so` runs an experimental linear backend with fresh measurements. Select the matching ngspice or Xyce build and omit the cache options. Start with one slot and watch device memory. Inspect accepted, fallback and rejected counts. A worker returning nonzero for lack of any accepted solve counts as an error.

## Receipts and metrics

For job 1, inspect `000001/worker.log`, `000001/grade/timings.jsonl` and `000001/grade/result.json` inside the output directory. Worker logs can contain sensitive details. The scheduler writes a separate line to `jobs.jsonl` as each job completes. The job number identifies the input and directory independently of completion order.

The last step writes `summary.json` and prints it to stdout. Interpret the fields as follows.

| Field | Definition |
| --- | --- |
| `completed` | Exit code zero and a correctly formed result containing a Boolean `passed` |
| `passed`, `failed` | Verdict counts among completed grades |
| `errors` | Nonzero worker exits, missing or invalid receipts, or worker I/O errors |
| `elapsed_s` | Batch wall time from dispatch to final collection |
| `grades_per_hour` | 3,600 × completed ÷ batch wall seconds, including time lost to errors |
| `p50_s`, `p95_s` | Nearest-rank percentiles of completed grades from worker launch preparation through receipt validation, including solver-slot waits and excluding time waiting for a worker. Both are null when none complete. |

Batch exit code 0 permits failed design verdicts. Exit code 1 signals infrastructure errors in a completed batch. Invalid inputs use code 2. An interrupted run can leave partial receipts. Check for the final summary and compare its job count with the manifest before using the run.

Measure identical workloads with one grade first. Increase concurrency while watching RAM, queue delays, throughput and electrical verdicts. A higher completion rate can coincide with longer waits for one design.
## Model selection

Use `--model-bins` on a separate uncached ngspice batch for eligible flattened transients. Follow [the model selection protocol](bins.md) and compare individual baseline and trial receipts with [the replay checker](compare.md). Count successful selections and bypasses separately. Experimental runs with all probes bypassed measure ordinary ngspice plus the selection overhead.
