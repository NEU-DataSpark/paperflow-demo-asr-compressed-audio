# D-004 Collection protocol

## What this is

A 1.0x reference point taken from another project, used only to check that this study's own 1.0x
run (in D-001 and D-002) gives a plausible WER. It is **not** an input to the frozen decision rule of H-001.

## Provenance

- Source project: `aicr-asr-research` (a separate, read-only local repository), commit `9a28c8f`.
- Source file: `outputs/site-data/results/scotus_test20_all/stage1_transcripts.csv`
- Source file sha256: `e784f181a3bdbd5b24e03650e2590d7e603b797daeae4e2b60b0c1371303d304`
- Rows kept: `model == whisper-turbo` (`openai/whisper-large-v3-turbo`) for recordings
  `2025-03-31_23-1345`, `2024-03-27_23-146` and `2024-12-02_23-824` (the same three arguments as S-010, S-011, S-012).
- Extraction: `python3 tools/extract_aicr_baseline.py <source file> data/D-004`. The transcript texts are
  dropped; only the metric columns are copied.

## Files

- `raw/aicr_whisper_turbo_1x.csv`: the three rows as stored upstream (durations, timing, GPU, word counts,
  substitutions, deletions, insertions, WER, normalizer, run id).
- `derived/baseline.csv`: errors (S + D + I) and WER per recording, and pooled WER = total errors / total reference words.

| Recording | Reference words | Errors | WER |
|---|---|---|---|
| 23-1345 | 9617 | 474 | 0.0493 |
| 23-146 | 10183 | 339 | 0.0333 |
| 23-824 | 10350 | 739 | 0.0714 |
| pooled | 30150 | 1552 | 0.0515 |

## Differences from this study's own runs

The upstream run is not the same setup as D-001, so only rough agreement is expected:

- Hardware: both on an NVIDIA L40S of the Explorer cluster, but in different jobs, with different decoding settings and software installs. Timings are therefore not compared and are not used.
- Backend and decoding: both use the Hugging Face Transformers pipeline in fp16 with sequential long-form decoding
  (`aicr_pipeline/stage1_transcribe.py`, `WhisperEngine`). Upstream adds a temperature-fallback safety net
  (temperatures 0.0-1.0, compression-ratio threshold 1.35, log-prob threshold -1.0, no-speech threshold 0.6);
  D-001 decodes greedily without fallback. (An earlier version of this note said the upstream run used a
  CTranslate2 backend; that setting in the upstream code applies to the CrisperWhisper models, not to whisper-turbo.)
- Normalizer: upstream uses `whisper_english+aicr_v3`; D-001 uses the Whisper English normalizer.
- The reference transcripts are cleaned versions of the same official Supreme Court transcripts in both cases.

A gap of more than about one WER point (absolute) between this baseline and the study's own 1.0x pooled WER
should be explained before the verdict is recorded.

## Check result (2026-12-21)

| Recording | D-004 baseline WER | D-002 at 1.0x |
|---|---|---|
| 23-1345 | 0.0493 | 0.0499 |
| 23-146 | 0.0333 | 0.0364 |
| 23-824 | 0.0714 | 0.0703 |
| pooled | 0.0515 | 0.0523 |

The pooled gap is 0.08 WER points, under the one-point limit; the largest per-recording gap is 0.31 points (23-146).
