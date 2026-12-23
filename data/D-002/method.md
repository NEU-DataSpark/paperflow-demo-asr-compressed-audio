# D-002 Derivation protocol

Derived from D-001 with `tools/score.py` (command in `dataset.yaml`, `derive.command`).

1. Normalize each reference (`D-001/raw/ref/<docket>.txt`) and each hypothesis (`D-001/raw/hyp/<docket>_<speed>.txt`)
   with the Whisper English text normalizer (S-001), as implemented in Transformers 5.19.0
   (`EnglishTextNormalizer`), with the spelling map from the model's `normalizer.json` (`D-001/raw/model/`).
2. Align the normalized word sequences with jiwer 4.0.0 (`process_words`) and count substitutions, deletions and
   insertions. Reference words = hits + substitutions + deletions.
3. Per recording and speed factor: WER = (S + D + I) / reference words (`derived/wer_by_recording.csv`).
4. Per speed factor: pooled WER = total errors / total reference words over the three recordings, and
   `wer_rel_increase` = pooled WER / pooled WER at 1.0x - 1 (`derived/wer_by_speed.csv`).

The normalizer differs from the `whisper_english+aicr_v3` normalizer of the D-004 baseline, so the reference word
counts differ slightly between the two (for example 9652 here and 9617 there for 23-1345).

## Errors per block (`derived/wer_blocks.csv`)

For the intervals of `rules/bootstrap-interval.yaml`, the derive script also writes the errors of each alignment per
block of 200 consecutive normalized reference words (`tools/wer_blocks.py`). Substitutions and deletions count in the
block of the reference word they concern; an insertion counts in the block of the reference word it is inserted
before, or in the last block when it follows the last word. Summed over the blocks of a recording and speed, the
counts equal the row of `derived/wer_by_recording.csv`; the script stops if they do not. The block table was added on
2026-12-22 from the same raw files; the other derived tables did not change.
