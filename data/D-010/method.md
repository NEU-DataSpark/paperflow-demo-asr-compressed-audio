# D-010 Collection protocol

Status: collected on 2026-12-23 (UTC) in Slurm job 12845556 (Explorer `short` partition, node d0146, 8 cores of an
AMD EPYC 7702). Added after the verdicts: no decision rule reads this dataset, and it is used only by context
products.

## Why

D-005 timed each configuration in 5 repetitions. This dataset repeats the same measurement with 15 repetitions, in
a new job on another node of the same type, to see how much the saving of parallel segments moves between rounds
and between jobs.

## What one run measures

Exactly as in D-005 (same script, `tools/tempo_split.py`, sha256 `d9711585...`, matching `script_sha256` in the env
file): one run turns one recording's MP3 into the 16 kHz mono 16-bit WAV that recognition reads, at one speed
factor, either with one ffmpeg process or with N parallel segments joined by the concat demuxer. The wall time is
taken from starting the first ffmpeg process until the final WAV is written.

## Design

- 3 recordings x 3 speed factors (1.5, 2.0, 3.0) x 4 segment counts = 36 configurations, 15 repetitions each, 540
  timed runs. Each repetition runs all 36 configurations in a new order (shuffled, seed 20261221, the D-005 seed),
  after one untimed warm-up run.
- MP3s copied to node-local `/tmp` first; all work files there. The MP3 hashes in the env file match
  `D-001/raw/audio.sha256`.
- 8 cores reserved (`-c 8`). The node was shared with other jobs, which the timing cannot exclude.
- No WAV is kept (`--keep-dir` points into node-local `/tmp`, removed at the end). Output lengths are in
  `raw/runs.csv` and equal those of D-005 for every configuration.

## Files

- `raw/runs.csv`: one row per timed run (wall time, output samples).
- `raw/job/`: `batch-12845556.sh` (the batch script as Slurm stored it), `env-12845556.json` (host, CPU,
  scheduler, software, script hash, audio hashes), `sacct-12845556.txt`, `run-report-12845556.csv`
  (hpc-operator run report built from `sacct` after the job, one closing row), `slurm-12845556.log`.
- `derived/`: built with `tools/score_revision.py`, the same tables and rules as D-005 in
  `tools/score_followup.py` (median over the repetitions, then summed over the recordings; `prep_saved` against
  1 segment at the same speed).

## Job record

| Job | Partition | Node | State | Elapsed | Allocated CPUs | Total CPU | Max RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12845556 | short | d0146 | COMPLETED 0:0 | 00:27:07 | 8 | 01:28:00 | 561 MB |

## Note on the node

The one-process wall time on d0146 was much longer than on d0142 in D-005, while the 4- and 8-segment times were
only somewhat longer, so the saving of parallel segments is larger here. The two jobs ran on the same CPU model
with the same software; what made the single process slower (other jobs on the node, clock speed) is not recorded.
