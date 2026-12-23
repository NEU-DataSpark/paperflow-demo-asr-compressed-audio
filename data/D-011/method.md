# D-011 Collection protocol

Status: collected on 2026-12-23 (UTC) in one Slurm GPU job (Explorer `sharing` partition, one NVIDIA L40S). Added in
the second revision, after the verdicts: no decision rule reads this dataset, and it is used only by context
products. Exploratory.

## Why

The time shares of D-008 (P-008) come from a profiler that synchronizes the GPU at the start and end of every encoder
call and every decoder step. Synchronization waits for the GPU at each call, so it could slow the many small decoder
steps more than the few large encoder calls and bias the shares. D-008 also showed the chunked method calling the
encoder about twice as often as it had batches. This dataset times the same runs with and without synchronization,
and records where each encoder call comes from.

## What one run measures

As in D-008 (`tools/asr_diag.py` imports the helpers of `tools/asr_revision.py`, sha256 `f50d407d...`, and
`tools/run_asr.py`, unchanged): one recording is prepared with ffmpeg at one speed factor and transcribed with one
decoding method. `asr_s` is the recognition wall time, CUDA-synchronized at its start and end only.

## Design

- 3 recordings x 4 speed factors (1.0, 1.25, 1.5, 2.0) x 2 methods (sequential, chunked batch 16) = 24 settings, each
  in three passes:
  - `plain`: no hooks. The wall time of the run.
  - `events`: forward hooks on the encoder and decoder that only record CUDA events at the start and end of every
    call, read after the run (no synchronization). They also count the chunks the pipeline cut and the encoder calls,
    and record the chain of Transformers functions on the Python stack above each encoder call.
  - `sync`: the D-008 profiler, unchanged (synchronized at every hook).
- All 72 runs in one order shuffled with seed 20261223, after one untimed warm-up run.
- MP3s copied to node-local `/tmp`; the MP3 hashes in the env file match `D-001/raw/audio.sha256`.

## Known defect: encoder rows

The events hook read the number of rows (audio windows) of each encoder call from the call's positional arguments.
The model passes `input_features` as a keyword, so every row count came out as 0 (`encoder_rows` in `raw/trace.csv`,
`rows` in `raw/callers.csv`). The column is kept as collected and is not used. D-014 repeats the events pass with the
hook reading the keyword and measures the rows.

## Files

- `raw/trace.csv`: one row per run and pass.
- `raw/callers.csv`: encoder calls per run (events pass) by the chain of functions above the call.
- `raw/hyp/<run id>.txt`: the hypothesis text of each run.
- `raw/job/`: `batch-12847452.sh` (the batch script as Slurm stored it; an earlier version of
  `tools/hpc/asr_diag.sbatch`, sha256 `f8e6bd52...`), `env-12847452.json` (script sha256 `89600c08...`, the version of
  `tools/asr_diag.py` in commit 0a3debf), `pip-freeze-`, `gpu-`, `sacct-`, `run-report-12847452.csv` and the
  Slurm log, as in D-008.
- `derived/`: built with `tools/score_diag.py`. `trace_by_config.csv` sums each setting and pass over the recordings;
  `callers_by_config.csv` sums the callers; `hyp_identity.csv` compares each hypothesis with the plain pass and with
  D-008 round 1.

## Job record

| Job | Runs | Node | GPU driver | State | Elapsed | Total CPU | Max RSS | Started (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12847452 | 72 runs (trace) | d4051 | 570.86.15 | COMPLETED 0:0 | 00:32:50 | 38:11.445 | 1.8 GB | 2026-12-23T09:30:26Z |

Every hypothesis is identical across the three passes and to D-008 round 1.
