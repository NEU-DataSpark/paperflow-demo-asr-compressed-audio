# D-014 Collection protocol

Status: collected on 2026-12-23 (UTC) in one Slurm GPU job (Explorer `sharing` partition, one NVIDIA L40S). Added in
the second revision, after the verdicts: no decision rule reads this dataset, and it is used only by context
products. Exploratory.

## Why

In D-008 and D-011 the chunked batch-16 method made about two encoder calls per batch of 16 chunks, and its encoder
time was close to two encodings of every chunk. D-011 was meant to count the rows (audio windows) of each encoder call
but recorded 0 because of a hook bug (see D-011 method.md). This dataset repeats the events pass of D-011 with the
hook fixed and records every encoder call.

## What one run measures

As the `events` pass of D-011 (`tools/asr_diag.py --mode encrows`, sha256 `9936406b...`; helpers
`tools/asr_revision.py` sha256 `f50d407d...` and `tools/run_asr.py`, unchanged): one recording is prepared with ffmpeg
at one speed factor and transcribed with one decoding method, with forward hooks that record CUDA events (no
synchronization). The encoder hook now reads `input_features` from the call's keyword arguments and records, for every
call, its rows, the feature frames per row and its CUDA-event time.

## Design

- 3 recordings x 2 speed factors (1.0, 2.0) x 2 methods (sequential, chunked batch 16) = 12 runs, in one order shuffled
  with seed 20261223, after one untimed warm-up run.
- MP3s copied to node-local `/tmp`; the MP3 hashes in the env file match `D-001/raw/audio.sha256`.

## Files

- `raw/trace.csv`: one row per run, the columns of D-011.
- `raw/enc_calls.csv`: one row per encoder call.
- `raw/hyp/<run id>.txt`: the hypothesis text of each run.
- `raw/job/`: `batch-12847754.sh` (`tools/hpc/asr_diag.sbatch`, sha256 `24cdf713...`), `env-12847754.json`,
  `pip-freeze-`, `gpu-`, `sacct-`, `run-report-12847754.csv` and the Slurm log, as in D-008.
- `derived/`: built with `tools/score_diag.py`. `encoder_calls_by_config.csv` sums each setting over the recordings;
  `hyp_identity.csv` compares each hypothesis with D-008 round 1.

## Job record

| Job | Runs | Node | GPU driver | State | Elapsed | Total CPU | Max RSS | Started (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12847754 | 12 runs (encrows) | d4050 | 595.58.03 | COMPLETED 0:0 | 00:06:10 | 06:39.569 | 1.8 GB | 2026-12-23T09:56:00Z |

Every hypothesis is identical to D-008 round 1.
