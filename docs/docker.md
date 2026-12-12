# Timing SKY130A rollouts in Docker

This Linux **amd64** worker runs the V3 physical checks, extracted-circuit simulations and digital flow. The public image recipe contains no submissions, reference answers, grader or split files. Only the grading host needs the private checkout. One image provides a stock CPU control and three experimental ngspice configurations.

## Build and check

Run from the VoltRoll checkout with Docker BuildKit. Allow roughly 20 GB of free space on overlay storage and more on a copying storage driver such as VFS. The worker itself is about 3.6 GB. Building requires internet access. Grading runs offline.

```sh
docker build --platform linux/amd64 -f docker/Dockerfile -t voltroll:sky130 .
docker run --rm --network none --read-only --tmpfs /tmp:rw,nosuid,size=4g voltroll:sky130
docker run --rm --gpus all --network none --read-only --tmpfs /tmp:rw,nosuid,size=4g \
  voltroll:sky130 voltroll.doctor --gpu
```

The third command requires a CUDA 12.9 compatible driver and NVIDIA Container Toolkit. It checks a double-precision CUDA kernel, then compares SKY130A inverter measurements against KLU and requires accepted cuDSS solves without recovery. Failure returns nonzero. It is a readiness test, so do not use its wall time as a benchmark. The non-GPU checks run a KLU transient, a Xyce divider, Magic technology loading, KLayout GDS generation, Netgen LVS, Yosys synthesis, OpenROAD LEF and Liberty loading, and Python imports.

To move the exact build to another private worker, use `docker save voltroll:sky130 | gzip -1 > worker.tar.gz` and record `sha256sum worker.tar.gz`. After verifying the checksum at the destination, use `docker load -i worker.tar.gz`. Record the image ID in both experiments. OS packages can change between rebuilds. Review third-party licenses before distributing an image.

## Recover submissions

Use Python 3.10+ and a local Docker daemon. Review any submitted programs before executing them. Keep private run directories outside the repository and the Docker build context. The grading process and submitted code share one container. **This is for trusted offline replay only.** Never mount these outputs into policy containers.

```sh
umask 077
python3 -m voltroll.archive "$SYNCED_RUN" --attempt best --out "$PRIVATE/recovered"
```

Point `SYNCED_RUN` at the directory with one task directory per child. The importer reads the worker's `history.jsonl` and `task_summary.json`, then looks for `sub_N` or `final_deliverables`. Use `--snapshots "$ROOT"` to supply other archived `$ROOT/TASK/sub_N` directories. Use `--attempt all` for a study of every submission, `last` or a specific number for a narrower run. The default selects the first passing attempt or the last completed one. The private audit keeps the original session time, Docker wall time and grade wall time separate where available.

Each recovered submission contains only recorded files matching every recorded SHA-256, including nested modules. The importer never executes logs or recreates designs from descriptions. Exit 1 means partial coverage. Inspect `audit.json` before making any suite-level claim. Incomplete attempts are omitted. A manifest is written only if there is at least one verified submission. The importer's checks assume trusted metadata and do not authenticate the source.

If starting with a reviewed submission instead of a saved run, a manifest is one JSON object per line. Paths are relative to the manifest or absolute. Keep each submission in its own directory without symbolic links.

```json
{"task_id":"YOUR_TASK_ID","submission_dir":"./submission"}
```

## Measure first, then compare

Set `MACROGEN` to the root of the matching private checkout and `PRIVATE` to a private output root. Use a fresh output path per invocation. A single profile records timings even for a negative verdict. Select the slot budget to match the original worker and available memory. The commands below are conservative examples.

```sh
manifest="$PRIVATE/recovered/manifest.jsonl"
python3 -m voltroll.study "$manifest" --grader "$MACROGEN" \
  --slots 4 --only toronto --out "$PRIVATE/history-schedule"

python3 -m voltroll.study "$manifest" --grader "$MACROGEN" \
  --slots 4 --candidate bins --repeat 3 --resident --out "$PRIVATE/cpu"

python3 -m voltroll.study "$manifest" --grader "$MACROGEN" \
  --slots 1 --baseline indexed --candidate gpu --repeat 3 --resident --out "$PRIVATE/cuda"
```

| Profile | Engine and scheduling |
|---|---|
| `stock` | Unmodified ngspice 47 KLU. Default control for paired studies. |
| `indexed` | ngspice 47 with indexed model lookup and faster KLU row setup. GPU hook inactive. |
| `bins` | Indexed worker plus verified model selection on eligible flattened transients. Counts selected and bypassed decks. |
| `gpu` | Same indexed binary with the checked CUDA cuDSS hook enabled for eligible Newton solves. Requires actual accepted solves. Counts fallbacks and rejections. |
| `xyce` | Single-rank Xyce with Gear and KLU, no chunking. Single-profile timings only. |
| `toronto` | Historical family settings with the supplied slot limit. ROM uses Xyce with chunks of four. SRAM overlaps Monte Carlo with PVT. ADC uses ngspice with chunks of four. CIM uses two ngspice threads and the datapath uses one. |

Use `--only` for any profile. For paired work, choose `--candidate indexed`, `bins` or `gpu`. The baseline can be `stock` or `indexed`. The two arms always use unchunked ngspice and share the same slots, threads and speculative setting. To evaluate speculative SRAM overlap on both arms, add `--speculative-mc`. Set `--threads 2` for the CIM studies. A GPU worker starts one CUDA context per running solver. Begin with one slot and monitor memory before increasing concurrency. `--gpus device=0` restricts device selection. Compare against the best parallel CPU schedule separately when evaluating deployment cost.

A standard study gives each grade a new, network-disabled, read-only container, read-only inputs, private output and a 4 GiB temporary filesystem. The worker runs with the mapped output owner, no Linux capabilities and a process limit. The default timeout is 1,800 seconds per grade, including Docker launch. With `--resident`, one container serves the repeats and profiles of **one submission**. Processes are fresh but share temporary storage and the job's output tree. This mode saves startup on slow storage and is only appropriate for mutually trusted trials. Persistent workers are removed at the end of each job, with an additional finite lifetime. A timeout stops the container and makes that pair ineligible.

## Read the evidence

- `study.md` lists per-run timings, verdicts, GPU counts and median stage times for up to five jobs per block. `stages.csv` has call counts, minimum, maximum, active time and span. Pivot by job, repeat, profile and stage. Never sum duplicated grade or container columns in the long table.
- `study.json` records the immutable image ID, input hashes, run order, preflight and experiment wall time, and comparison results. A resident study records setup and teardown separately. Per-run `container_s` means elapsed Docker exec time in that mode. For fresh starts it includes Docker run and teardown. `grade_wall_s` excludes process and container startup. Compare like with like.
- Each worker directory has `timing.md`, `timing.json` and a private log when available. `data/grade/` holds raw receipts, extracted circuits and simulator logs. A failed launch may have only a log and status. Stage active time is the union of measured intervals. Span includes idle gaps. Concurrent stages overlap. The busiest stage need not be on the critical path.
- Ratios divide control time by candidate time. Values below 1 mean a slowdown. The summary withholds a suite ratio unless **every requested pair** passed with matching coverage, eligible solver evidence, matching decks and PEX bytes, and identical named measurements or DC samples at recorded precision. No result cache is enabled. A negative verdict, incomplete coverage, timeout, numerical difference or unused accelerator cannot produce a ratio. Paired order alternates. An unchanged verdict alone does not establish numerical equivalence.
- This comparison covers the manifest only. It cannot certify an entire historical benchmark if any attempts were unavailable. A chunked or Xyce replay can be timed separately but is ineligible for a strict unchunked ngspice ratio. Full waveforms are outside the measurement check.

For an existing grade directory or earlier native timing archive, regenerate a table without running EDA tools.

```sh
python3 -m voltroll.timeline "$GRADE" --markdown "$PRIVATE/grade.md" -o "$PRIVATE/grade.json"
python3 -m voltroll.timeline "$TIMING_ARCHIVE" --case t2 --markdown "$PRIVATE/t2.md"
```

Older solver records without a usable phase tag are grouped as unlabelled. New runs tag SVNM, PVT, Monte Carlo, Liberty and model probes. Avoid inferring successful completion from an absent return code.

## Included tools and boundaries

The worker uses the pinned IIC OSIC Tools 2026.11 amd64 layers and Ciel SKY130A common files, primitive devices and the HD LEF, technology LEF and TT Liberty used for the digital flow. The pinned ngspice source, compiler flags and install tree are shared between the control and patched binary. The build checks download hashes. NVIDIA libraries come from CUDA 12 wheels. See [the recipe](../docker/Dockerfile), [the EDA pins](../docker/fetch_eda.py) and [Python package versions](../docker/requirements.txt).

Magic, KLayout, Netgen, Xyce, Yosys and OpenROAD run their native CPU checks. The CUDA geometry, connectivity, antenna, constraint, parasitic and wire-length modules are separate experiments. They do not waive the official rules or replace the authoritative physical checks. The Level 1 isolated-cell simulator does not stand in for extracted BSIM4 SRAM.

```sh
docker run --rm --gpus all --network none voltroll:sky130 \
  voltroll.sram --backend cuda --batch 1024 --repeat 3 --check 8
```

## Measured results

### Local Docker replay

A 4-CPU, 16 GiB Linux worker ran the built image with the rootless Docker 29.9.2 VFS storage driver. The diagnostic used the real compiler and physical checks on a 128 × 16 ROM, a synthetic payload, just one address and one TT corner. The flattened extraction yielded 5,211 resistors. Each run checked 16 bits. This shortened stimulus excludes most of the work in a full benchmark. The six grades in three matched pairs passed without cache hits. Each pair had identical original decks, PEX content and all 16 measurements at recorded precision.

| Measured seconds | Stock KLU | Indexed with model selection | Stock / trial |
|---|---:|---:|---:|
| Fresh container, one pair, including creation and removal | 63.90 | 61.44 | 1.04× |
| Grader inside those containers | 26.79 | 17.16 | 1.56× |
| Resident Docker exec, mean of two trials in alternating order | 25.43 | 18.10 | 1.41× |
| Resident grader, mean | 24.91 | 17.45 | 1.43× |
| Resident simulation including queue, selection and validation, mean | 17.34 | 9.02 | 1.92× |

The resident container took 47.39 s to start and remove. The whole four-grade experiment, including preflight, took 176.83 s. The VFS driver copies the image for new containers. Expect different startup costs on overlay storage. With just two resident pairs on a shared worker, these are diagnostic measurements. [Timing records for all six runs](../benchmarks/docker-rom.json) include each physical stage and simulation. No private layouts or stimuli are included.

The following table uses median active seconds across the two resident repeats. Both arms ran the same physical tools. Their timing differences reflect run-to-run variation. Solver and physical rows overlap other rows.

| Stage | Stock KLU | Indexed with model selection |
|:---|---:|---:|
| Python compiler | 0.509 | 0.415 |
| Magic full DRC | 2.230 | 2.693 |
| KLayout MR DRC | 4.798 | 5.658 |
| Magic antenna | 2.262 | 2.457 |
| Magic LVS extraction | 1.453 | 1.778 |
| Netgen LVS comparison | 0.063 | 0.093 |
| Magic RC extraction | 1.918 | 1.969 |
| SPICE PVT and carry | 17.307 | 8.815 |
| SPICE model probe | – | 0.094 |
| All physical checks | 7.014 | 7.958 |
| All solver processes | 17.307 | 8.909 |
| Solver slot wait | 0.001 | 0.001 |
| Model selection including probes | – | 0.161 |
| Simulation including queue and validation | 17.336 | 9.021 |

The single TT transient appears in the PVT row. Neither arm ran SVNM, Monte Carlo, Liberty checks or P&R on this fixture.

### A100 worker

The public build scripts from `6bbfe30` ran in a separate Ubuntu 24.04 job on one A100 SXM4 80 GB. This tested the runtime installation directly. The local Docker image was exercised on CPU. No private grader or submission went to the GPU job.

- All ten readiness checks passed. The TT inverter took 4.03 s for KLU and 4.78 s for the plugin, with 372 accepted cuDSS solves and matching printed measurements. These checks include startup and run under different concurrent load. They do not show a GPU speedup.
- A further SKY130A inverter test with an offset and output RC accepted 1,465 TT, 1,459 SS and 1,464 FF solves with zero rejections or fallbacks. The three named measurements at each corner agreed with KLU within the [test tolerances](../native/tests/check_ngspice.py).
- The isolated Level 1 simulator ran 1,024 cells in 15.43 ms warm and 779 ms cold. Eight ngspice control lanes agreed logically and had maximum sample error of 41.3 nV. These cells have no coupled extracted array.
- Six CUDA component tests ran. The spacing query matched 45 differential cases. Three 196,608-device connectivity signatures took 20.40 ms warm versus 248.34 ms on CPU, excluding preparation. A complete eight-deck resistor reduction was slower on GPU, 92.57 ms versus 80.56 ms. Offloading only the isolated star calculation was faster. The [GPU record](../benchmarks/docker-a100.json) also covers antenna ratios, placement wire lengths and 58 constraint systems.

The GPU tests establish component behavior. A claim about GPU speed on a full design requires an actual paired replay of that design.
