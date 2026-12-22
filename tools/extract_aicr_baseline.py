#!/usr/bin/env python3
"""Copy the 1.0x whisper-large-v3-turbo rows for the study's three recordings out of the
aicr-asr-research stage-1 transcripts table, without the transcript texts.

Usage: python3 tools/extract_aicr_baseline.py <aicr stage1_transcripts.csv> data/D-004

Writes raw/aicr_whisper_turbo_1x.csv (one row per recording, the values as stored upstream) and
derived/baseline.csv (per recording and pooled WER = errors / reference words). Standard library only.
"""
import csv
import hashlib
import sys
from pathlib import Path

RECORDINGS = ["2025-03-31_23-1345", "2024-03-27_23-146", "2024-12-02_23-824"]
MODEL = "whisper-turbo"
KEEP = ["recording_id", "model", "model_id", "duration_s", "transcribe_time_s", "real_time_factor", "gpu",
        "n_ref_words", "hits", "substitutions", "deletions", "insertions", "wer", "normalizer", "run_id", "created_at"]

src, out = Path(sys.argv[1]), Path(sys.argv[2])
csv.field_size_limit(1 << 30)
with src.open(newline="", encoding="utf-8") as fh:
    rows = [r for r in csv.DictReader(fh) if r["model"] == MODEL and r["recording_id"] in RECORDINGS]
rows.sort(key=lambda r: RECORDINGS.index(r["recording_id"]))
assert [r["recording_id"] for r in rows] == RECORDINGS, "expected exactly one row per recording"

with (out / "raw" / "aicr_whisper_turbo_1x.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=KEEP, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in KEEP})

errors = words = 0
with (out / "derived" / "baseline.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["recording", "n_ref_words", "errors", "wer"])
    for r in rows:
        e = int(r["substitutions"]) + int(r["deletions"]) + int(r["insertions"])
        n = int(r["n_ref_words"])
        errors, words = errors + e, words + n
        w.writerow([r["recording_id"].split("_", 1)[1], n, e, f"{e / n:.6f}"])
    w.writerow(["pooled", words, errors, f"{errors / words:.6f}"])

print("source sha256", hashlib.sha256(src.read_bytes()).hexdigest())
