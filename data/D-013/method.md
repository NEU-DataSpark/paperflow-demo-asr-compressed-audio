# D-013 Collection protocol

Status: collected on 2026-12-23 (UTC) in Slurm jobs 12847455, 12847457 (Explorer `short` partition, nodes d0143, d0144,
8 cores of an AMD EPYC 7702 each). Added in the second revision, after the verdicts: no decision rule reads this
dataset, and it is used only by context products. Exploratory.

## Why

D-005 (node d0142) and D-010 (node d0146) ran the same timing and gave different savings for parallel segments:
4 segments at 2.0x saved less than 40% in D-005 and more in D-010. D-010's note suggested that the single process
was slower on d0146, but neither job recorded how busy its node was. This dataset repeats the timing on several
nodes of the same CPU model, including d0142 where possible, and records the node load during each job, so the
saving can be read next to how loaded the node was.

## What one run measures

Exactly as in D-005 (same script, `tools/tempo_split.py`, sha256 `d9711585...`, matching `script_sha256` in each
env file): one run turns one recording's MP3 into the 16 kHz mono 16-bit WAV that recognition reads, at one speed
factor, either with one ffmpeg process or with N parallel segments joined by the concat demuxer. The wall time is
taken from starting the first ffmpeg process until the final WAV is written.

## Design

- 3 recordings x 3 speed factors (1.5, 2.0, 3.0) x 4 segment counts = 36 configurations, 5 repetitions each (as
  in D-005), 180 timed runs per node. Each repetition runs all 36 configurations in a new order (shuffled, seed
  20261221, the D-005 seed), after one untimed warm-up run.
- One job per node, each pinned to its node with `-w`. 8 cores reserved (`-c 8`); the node is shared with other
  jobs, which the timing cannot exclude but the load record describes.
- Load record (`tools/hpc/tempo_split_load.sbatch`, sha256 `984d30c8...`): a sampler started before the timing
  writes, every 5 s, the node's load averages (`/proc/loadavg`), the number of runnable processes, and the mean
  clock of this job's cores and of all cores (`/proc/cpuinfo`). At the start and end of the job, `scontrol show
  node` gives the node's allocated CPUs, total CPUs and CPU load. No other user's job, name or process is recorded.
- MP3s copied to node-local `/tmp` first; all work files there. The MP3 hashes in each env file match
  `D-001/raw/audio.sha256`. No WAV is kept.

## Files

- `raw/<node>/runs.csv`: one row per timed run (wall time, output samples).
- `raw/<node>/job/`: `batch-<job>.sh` (the batch script as Slurm stored it), `env-<job>.json` (host, CPU,
  scheduler, software, script hash, audio hashes), `load-<job>.csv` (the 5 s load samples), `node-<job>.csv`
  (Slurm's node state at start and end), `sacct-<job>.txt`, `run-report-<job>.csv` (hpc-operator run report),
  `slurm-<job>.log`.
- `derived/`: built with `tools/score_diag.py`. `tempo_by_config.csv` uses the D-005 rule (median over the
  repetitions, then summed over the recordings; `prep_saved` against 1 segment at the same speed, same node).
  `load_by_node.csv` summarises each node's load record.

## Job record

| Job | Partition | Node | State | Elapsed | Allocated CPUs | Total CPU | Max RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12847455 | short | d0143 | COMPLETED 0:0 | 00:07:15 | 8 | 26:33.300 | 354 MB |
| 12847457 | short | d0144 | COMPLETED 0:0 | 00:05:52 | 8 | 23:36.816 | 407 MB |
A third job, 12847454, was pinned to d0142, the node of D-005. The short partition's queue held it as pending, with a predicted start about nine hours after the others ran, and it was cancelled before it started so the revision could close; no data from d0142 is in this dataset.
