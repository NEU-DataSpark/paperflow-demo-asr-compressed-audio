# D-007 Collection protocol

Status: collected on 2026-12-21 in Slurm job 12781361 (Explorer `sharing` partition, node d4050, one NVIDIA L40S,
8 cores of an Intel Xeon Gold 6442Y, 32 GB). Question: Q-005 (H-003).

## Procedure

1. Audio: each recording's MP3 (hashes as in `D-001/raw/audio.sha256`) converted to a 16 kHz mono WAV at 1.0x,
   1.25x, 1.5x and 2.0x with the D-001 ffmpeg filters (`atempo`), timed as `prep_s`.
2. Recognition: `tools/asr_followup.py --mode chunked`: Hugging Face pipeline in chunked mode,
   `chunk_length_s=30` (default stride, 5 s on each side), `batch_size=16`, `return_timestamps=True`, greedy, no
   temperature fallback, fp16, English. Model loaded once (1.4 s) and warmed up once with the same call (3.4 s).
   `asr_s` is CUDA-synchronized. Runs in the order recording by recording, speed factors ascending; one run each.
3. Scoring: `tools/score_followup.py` (same normalizer, references and alignment as `tools/score.py`);
   `wer_rel_increase` and `time_saved` are against 1.0x under the same chunked decoding.

## What to keep in mind

- The pipeline warns that chunked long-form decoding is experimental for sequence-to-sequence models. At 1.0x the
  chunked transcripts have many more insertions than the sequential D-001 ones (1,101 against 306), mostly at
  chunk joins, so the 1.0x baseline of this decoding is weaker (pooled WER 0.0813 against 0.0523).
- Same GPU type as D-001 but another node (d4050 against d4051) and another driver (595.58.03 against 570.86.15).

## Job record

| Job | Partition | Node | State | Elapsed | Total CPU | Max RSS | GPU util (mean / max) | GPU memory max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12781361 | sharing | d4050 | COMPLETED 0:0 | 00:03:56 | 04:37.2 | 4.04 GB | 50% / 100% | 3.4 GB |

The job waited about 36 minutes in the queue for the same reason as D-006. Files in `raw/job/` as in D-006.

Scripts: `tools/asr_followup.py` (sha256 `07f72051...`), `tools/hpc/asr_followup.sbatch` (sha256 `5092cb03...`).

## Errors per block (`derived/wer_blocks.csv`)

For the intervals of `rules/bootstrap-interval.yaml`, the derive script also writes the errors of each alignment per
block of 200 consecutive normalized reference words (`tools/wer_blocks.py`). Substitutions and deletions count in the
block of the reference word they concern; an insertion counts in the block of the reference word it is inserted
before, or in the last block when it follows the last word. Summed over the blocks of a recording and speed, the
counts equal the row of `derived/wer_by_recording.csv`; the script stops if they do not. The block table was added on
2026-12-22 from the same raw files; the other derived tables did not change.
