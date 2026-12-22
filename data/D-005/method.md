# D-005 Collection protocol

Status: collected on 2026-12-21 in Slurm job 12781155 (Explorer `short` partition, node d0142, 8 cores of an AMD
EPYC 7702). Question: Q-003 (H-002).

## What one run measures

One run turns one recording's MP3 into the 16 kHz mono 16-bit WAV that recognition reads, at one speed factor,
with the same ffmpeg filters as D-001 (`atempo=f` up to 2.0x; two chained `atempo=sqrt(f)` above 2.0x). The wall
time is taken from starting the first ffmpeg process until the final WAV is written.

- **1 segment:** one ffmpeg process on the whole file, the D-001 method.
- **N segments (2, 4, 8):** the input timeline is cut into N equal parts (cut points rounded to 1 ms). N ffmpeg
  processes start at once, each with accurate input seeking (`-ss start -t length` before `-i`), the same filter
  and output format. One more ffmpeg joins the N WAVs with the concat demuxer, without re-encoding.

## Design

- 3 recordings x 3 speed factors (1.5, 2.0, 3.0) x 4 segment counts = 36 configurations, 5 repetitions each, 180
  timed runs. Each repetition runs all 36 configurations in a new order (shuffled, fixed seed 20261221), so a slow
  period of the node does not fall on one configuration. One untimed warm-up run comes first.
- The three MP3s are copied to node-local `/tmp` first, and all work files are written there, so the shared file
  system does not enter the timing. The MP3 hashes match `D-001/raw/audio.sha256`.
- 8 cores reserved (`-c 8`), so with 8 segments every process has its own core; the node was shared with other
  jobs, which the timing cannot exclude.
- After the timing, the 2.0x WAVs made with 1, 4 and 8 segments were written once more (untimed) to the task folder
  for D-006; their hashes and lengths are in `raw/keep.sha256`.

## Files

- `raw/runs.csv`: one row per timed run (wall time, output samples).
- `raw/keep.sha256`: the nine WAVs handed to D-006.
- `raw/job/`: `env-12781155.json` (host, CPU, scheduler, software, script hash, audio hashes),
  `sacct-12781155.txt`, `run-report-12781155.csv` (hpc-operator usage samples), `slurm-12781155.log`
  (the user's scratch path is replaced by `$HPC_ROOT`).
- `derived/`: built with `tools/score_followup.py` (median over the five repetitions, then summed over the
  recordings; `prep_saved` against 1 segment at the same speed; `extra_out_ms` = how much longer the joined output
  is than the 1-segment output, summed over the recordings).

## Job record

| Job | Partition | Node | State | Elapsed | Allocated CPUs | Total CPU | Max RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12781155 | short | d0142 | COMPLETED 0:0 | 00:07:45 | 8 | 26:38.9 | 549 MB |

Scripts: `tools/tempo_split.py` (sha256 `d9711585...`, matches `script_sha256` in the env file),
`tools/hpc/tempo_split.sbatch` (sha256 `6dfe256e...`).

## Note on the threshold

The H-002 threshold (at least 40% saved with 4 segments at 2.0x) was set after an exploratory probe on a local
Ryzen 9 7945HX with ffmpeg 9.0.3; that probe is not study data. This dataset was collected after the rule was
frozen, on a different CPU.
