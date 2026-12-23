# D-006 Collection protocol

Status: collected on 2026-12-21 in Slurm job 12781416 (Explorer `sharing` partition, node d4050, one NVIDIA L40S,
8 cores of an Intel Xeon Gold 6442Y, 32 GB). Question: Q-004 (H-002).

## Procedure

1. Audio: the nine 2.0x WAVs that D-005 (job 12781155) made from the three recordings with 1 segment (one ffmpeg
   process), 4 segments and 8 segments. Their SHA-256 in `D-005/raw/keep.sha256` and in `raw/job/env-12781416.json`
   agree. No new audio preparation was done, so `prep_s` is 0 in `raw/runs.csv`.
2. Recognition: `tools/asr_followup.py --mode wavs`, which reuses the helpers of `tools/run_asr.py` (unchanged,
   sha256 `2f237eda...`) and decodes exactly as D-001: Hugging Face pipeline, sequential long-form
   (`return_timestamps=True`), greedy, no temperature fallback, fp16, English. Model loaded once (0.9 s) and warmed
   up once (2.0 s) before the runs. Runs in the order recording by recording, 1, 4, 8 segments.
3. Scoring: `tools/score_followup.py`, the same normalizer, references (`D-001/raw/ref/`) and alignment as
   `tools/score.py`. `wer_abs_diff_points` = |pooled WER - pooled WER with 1 segment| x 100.

## Check against D-001

The 1-segment runs repeat the D-001 2.0x runs on another node of the same GPU type and give the same error counts
(2,702 errors, pooled WER 0.088972), so the recognition is repeatable here.

## Job record

| Job | Partition | Node | State | Elapsed | Total CPU | Max RSS | GPU util (mean / max) | GPU memory max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12781416 | sharing | d4050 | COMPLETED 0:0 | 00:05:12 | 05:17.1 | 1.85 GB | 44% / 55% | 2.4 GB |

The job waited 37 minutes in the queue because the account's sharing limit (2 running jobs) was taken by other
jobs. Files in `raw/job/`: env, nvidia-smi samples every 10 s, pip freeze (identical to D-001), sacct,
hpc-operator run report, Slurm log (the user's scratch path is replaced by `$HPC_ROOT`).

Scripts: `tools/asr_followup.py` (sha256 `07f72051...`, matches the env file), `tools/hpc/asr_followup.sbatch`
(sha256 `5092cb03...`).

## Errors per block (`derived/wer_blocks.csv`)

For the intervals of `rules/bootstrap-interval.yaml`, the derive script also writes the errors of each alignment per
block of 200 consecutive normalized reference words (`tools/wer_blocks.py`). Substitutions and deletions count in the
block of the reference word they concern; an insertion counts in the block of the reference word it is inserted
before, or in the last block when it follows the last word. Summed over the blocks of a recording and segments, the
counts equal the row of `derived/wer_by_recording.csv`; the script stops if they do not. The block table was added on
2026-12-22 from the same raw files; the other derived tables did not change.
