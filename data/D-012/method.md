# D-012 Collection protocol

Status: collected on 2026-12-23 (UTC) in one Slurm GPU job (Explorer `sharing` partition, one NVIDIA L40S). Added in
the second revision, after the verdicts: no decision rule reads this dataset, and it is used only by context
products. Exploratory.

## Why

D-009 decoded with Whisper's temperature fallback switched on and reported only the WER. It did not record how often
the fallback fired, which threshold a window failed, or what the fallback cost in time, and D-009 had no greedy run
in the same job to time it against. This dataset decodes every setting both ways in one job and counts every window
decode.

## What one run measures

`tools/asr_diag.py --mode fallback` (sha256 `f1fd2617...`; helpers `tools/asr_revision.py` sha256 `f50d407d...`
and `tools/run_asr.py`, unchanged): one recording is prepared with ffmpeg at one speed factor and transcribed with
sequential long-form decoding, either with the fallback of D-009 (temperatures 0.0 to 1.0 in steps of 0.2,
compression-ratio threshold 1.35, log-probability threshold -1.0) or greedy as D-008. The model's `_need_fallback`
is wrapped: every call is one decode of one 30 s window, and the wrapper records its temperature, the decision of
transformers, the compression ratio and the average log-probability, and whether each exceeds its threshold. The
thresholds are read from the constants of `tools/asr_revision.py`, because the greedy variant leaves them unset in
the generation config. The recognition time is taken as in D-008, CUDA-synchronized at start and end.

A first submission of this job (12847534) stopped in its first fallback-counting run: the wrapper compared with
`generation_config` thresholds, which are unset (None) in the greedy variant. No result of it is used; the script
was fixed to read the constants and submitted again.

## Design

- 3 recordings x 4 speed factors (1.0, 1.5, 2.0, 3.0) x 2 variants (fallback, default) = 24 runs, in one order
  shuffled with seed 20261223, after one untimed warm-up run.
- MP3s copied to node-local `/tmp`; the MP3 hashes in the env file match `D-001/raw/audio.sha256`.

## Files

- `raw/fallback.csv`: one row per run.
- `raw/windows.csv`: one row per window decode.
- `raw/hyp/<run id>.txt`: the hypothesis text of each run.
- `raw/job/`: `batch-12848085.sh` (`tools/hpc/asr_diag.sbatch`, sha256 `24cdf713...`), `env-12848085.json`,
  `pip-freeze-`, `gpu-`, `sacct-`, `run-report-12848085.csv` and the Slurm log, as in D-008.
- `derived/`: built with `tools/score_diag.py`. `fallback_by_config.csv` sums each setting over the recordings with
  the pooled WER; `hyp_identity.csv` compares each fallback hypothesis with D-009 and each default hypothesis with
  D-008 round 1.

## Job record

| Job | Runs | Node | GPU driver | State | Elapsed | Total CPU | Max RSS | Started (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12848085 | 24 runs (fallback) | d4050 | 595.58.03 | COMPLETED 0:0 | 00:14:57 | 18:37.535 | 4.4 GB | 2026-12-23T10:27:53Z |

Hypotheses identical to the earlier run: 10 of 12 with fallback (against
D-009), 9 of 9 without it (against D-008 round 1).
At 3.0x the fallback hypotheses of two recordings differ from D-009: windows that fell back were decoded again by sampling at a temperature above 0, which is random, so they differ between jobs. Every greedy hypothesis at 1.0x to 2.0x equals D-008 round 1, and the greedy WER at 3.0x equals that of D-002.