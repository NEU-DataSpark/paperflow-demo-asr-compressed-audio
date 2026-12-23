# D-009 Collection protocol

Status: collected on 2026-12-23 (UTC) in two Slurm GPU jobs, one per variant (Explorer `sharing` partition, one
NVIDIA L40S each). Added after the verdicts: no decision rule reads this dataset, and it is used only by context
products.

## Why

D-001 decoded each setting once, greedily and without Whisper's temperature fallback. Two questions follow: how
much the pooled WER moves when the input changes in a way nobody would hear, and whether the fallback that
Whisper uses by default changes the WER at the higher speed factors.

## What one run measures

As in D-001 (`tools/asr_revision.py` reuses the helpers of `tools/run_asr.py`, unchanged): one recording is
prepared with ffmpeg at one speed factor and transcribed with sequential long-form decoding. Only WER is used
from this dataset; the times are recorded but not analysed.

## Design

- `offsets`: after the time-compressed 16 kHz WAV is read, the first 0, 10, 20, 30 or 40 ms are dropped before
  recognition. This moves where the 30-second windows of sequential decoding fall, without changing what is
  said. 3 recordings x 3 speed factors (1.0, 1.25, 1.5) x 5 offsets = 45 runs, greedy decoding as D-001. The run
  with offset 0 repeats D-001 on another job.
- `fallback`: Whisper's temperature fallback on (temperatures 0.0 to 1.0 in steps of 0.2,
  `compression_ratio_threshold` 1.35, `logprob_threshold` -1.0); a window is decoded again at a higher
  temperature only when its output fails these thresholds. 3 recordings x 4 speed factors (1.0, 1.5, 2.0, 3.0) =
  12 runs.
- MP3s copied to node-local `/tmp`; the MP3 hashes in the env files match `D-001/raw/audio.sha256`. The
  references are those of D-001.

## Files

- `raw/runs.csv`: one row per run, both variants.
- `raw/hyp/<run id>.txt` and `.json`: the hypothesis text and its timestamped segments.
- `raw/job/`: per job, `batch-<job>.sh`, `env-<job>.json`, `pip-freeze-<job>.txt`, `gpu-<job>.csv`,
  `sacct-<job>.txt`, `run-report-<job>.csv` and `slurm-<job>.log`, as in D-008.
- `derived/`: built with `tools/score_revision.py`; WER pooled over the recordings with the D-001 normalizer.

## Job record

| Job | Runs | Node | GPU driver | State | Elapsed | Total CPU | Max RSS | First run started (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12845539 | fb (12 runs) | d4050 | 595.58.03 | COMPLETED 0:0 | 00:08:11 | 09:54.188 | 4.4 GB | 2026-12-23T07:40:07Z |
| 12845540 | off (45 runs) | d4051 | 570.86.15 | COMPLETED 0:0 | 00:28:51 | 31:24.490 | 1.8 GB | 2026-12-23T07:42:10Z |

The two jobs ran on different nodes with different GPU drivers. The 0 ms offset run, on the node and
driver of D-001, reproduces the WER of D-002 at every factor. The fallback runs, on the other node,
reproduce it at 1.0x, 1.5x and 2.0x.
