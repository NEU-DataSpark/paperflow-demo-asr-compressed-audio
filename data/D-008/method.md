# D-008 Collection protocol

Status: collected on 2026-12-23 (UTC) in five Slurm GPU jobs, one per round (Explorer `sharing` partition, one
NVIDIA L40S each). Added after the verdicts: no decision rule reads this dataset, and it is used only by context
products.

## Why

D-001 (sequential decoding) and D-007 (chunked batched decoding) were each timed once, in separate jobs on two
different nodes with two different GPU drivers. That leaves two questions open: how much the times move between
runs, and whether the gap between the methods is a property of the methods or of the jobs. Here every round times
both methods, plus chunked decoding with a larger batch, in one job, so within a round they share the GPU, node,
driver, software and load. Round 1 also measures where recognition time goes (encoder, decoder, the rest).

## What one run measures

Exactly as in D-001 and D-007 (`tools/asr_revision.py` reuses the helpers of `tools/run_asr.py`, unchanged,
whose hash is `helpers_run_asr_sha256` in the env file): one run prepares one recording at one speed factor with
ffmpeg (`prep_s`), reads the WAV (`load_s`) and transcribes it (`asr_s`, CUDA synchronized before and after).
`total_s` is their sum. The model is loaded once per job and warmed up on one untimed run.

## Design

- Methods: `seq` (sequential long-form, as D-001), `b16` (chunked, `chunk_length_s=30`, `batch_size=16`, as D-007)
  and `b64` (the same with `batch_size=64`).
- 3 recordings x 4 speed factors (1.0, 1.25, 1.5, 2.0) x 3 methods = 36 settings per round, in an order shuffled
  with the round number as seed.
- Five rounds, each its own Slurm job. The jobs were placed by the scheduler; the node and driver of each are in
  the job record below. Rounds on the D-001 node (d4051) and the D-007 node (d4050) are both included.
- Round 1 adds a profiled pass after the timed runs: every setting is transcribed once more with forward hooks on
  the encoder and the decoder. Each hook synchronizes the GPU, so these times are longer than the timed runs and
  serve only to split recognition time into parts (`raw/components.csv`).
- Greedy decoding without temperature fallback, as D-001 and D-007; the hypotheses are expected to be the same in
  every round, and `derived/wer_by_run.csv` checks this (`same_as_round1`).
- MP3s copied to node-local `/tmp`; the MP3 hashes in the env files match `D-001/raw/audio.sha256`. The
  references are those of D-001 (`D-001/raw/ref/`).

## Files

- `raw/runs.csv`: one row per timed run, all rounds.
- `raw/components.csv`: the profiled pass of round 1.
- `raw/hyp/<run id>.txt` and `.json`: the hypothesis text and its timestamped segments.
- `raw/job/`: per job, `batch-<job>.sh` (the batch script as Slurm stored it), `env-<job>.json` (host, CPU, GPU,
  driver, software, model hash, script hashes, audio hashes, run order), `pip-freeze-<job>.txt`, `gpu-<job>.csv`
  (nvidia-smi samples every 10 s), `sacct-<job>.txt`, `run-report-<job>.csv` (hpc-operator run report) and
  `slurm-<job>.log`.
- `derived/`: built with `tools/score_revision.py`. Times: per recording the median over the rounds, then summed
  over the recordings. WER: pooled over the recordings, from round 1, with the D-001 normalizer.

## Job record

| Job | Runs | Node | GPU driver | State | Elapsed | Total CPU | Max RSS | First run started (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12845493 | r1 (36 runs) | d4050 | 595.58.03 | COMPLETED 0:0 | 00:30:06 | 34:28.364 | 4.7 GB | 2026-12-23T07:04:24Z |
| 12845537 | r2 (36 runs) | d4051 | 570.86.15 | COMPLETED 0:0 | 00:16:20 | 17:08.592 | 4.3 GB | 2026-12-23T07:26:52Z |
| 12846131 | r3 (36 runs) | d4050 | 595.58.03 | COMPLETED 0:0 | 00:14:48 | 17:09.172 | 2.1 GB | 2026-12-23T07:48:26Z |
| 12846241 | r4 (36 runs) | d4050 | 595.58.03 | COMPLETED 0:0 | 00:14:59 | 17:09.266 | 2.2 GB | 2026-12-23T08:03:17Z |
| 12846355 | r5 (36 runs) | d4051 | 570.86.15 | COMPLETED 0:0 | 00:14:53 | 17:10.069 | 2.1 GB | 2026-12-23T08:11:52Z |

Rounds 1, 3 and 4 ran on d4050 and rounds 2 and 5 on d4051. The round 1 job ran about twice as long as the
others because of its profiled pass.

## Notes

- The GPU driver differs between the two nodes (595.58.03 on d4050, 570.86.15 on d4051), as it did between D-007
  and D-001. Because every round contains all three methods, the comparison between methods does not depend on it.
- The pipeline warns that chunked long-form decoding of this model is experimental.
