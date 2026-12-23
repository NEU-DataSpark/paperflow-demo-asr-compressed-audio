#!/usr/bin/env python3
"""Build D-002 (WER by speed factor) and D-003 (time by speed factor) from the raw runs in D-001.

Run from the study root:
  uv run --no-project --with transformers==5.19.0 --with jiwer==4.0.0 python tools/score.py

Reads   data/D-001/raw/runs.csv, raw/hyp/<docket>_<speed>.txt, raw/ref/<docket>.txt, raw/model/normalizer.json
Writes  data/D-002/derived/wer_by_recording.csv, data/D-002/derived/wer_by_speed.csv,
        data/D-002/derived/wer_blocks.csv (errors per block of 200 reference words, tools/wer_blocks.py)
        data/D-003/derived/time_by_recording.csv, data/D-003/derived/time_by_speed.csv

WER: reference and hypothesis are normalized with the Whisper English text normalizer (the spelling map is the
model's normalizer.json), then aligned with jiwer. Pooled WER per speed = total (S + D + I) / total reference words
over the three recordings. wer_rel_increase = pooled WER / pooled WER at 1.0x - 1.
Time: total_s = prep_s + load_s + asr_s per run, summed over the three recordings per speed;
time_saved = 1 - total at that speed / total at 1.0x.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import jiwer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from wer_blocks import HEADER as BLOCK_HEADER, block_counts

RAW = Path("data/D-001/raw")
SPEEDS = ["1.0", "1.25", "1.5", "1.75", "2.0", "2.5", "3.0"]


def write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    norm = EnglishTextNormalizer(json.loads((RAW / "model" / "normalizer.json").read_text()))
    with (RAW / "runs.csv").open(newline="") as fh:
        runs = list(csv.DictReader(fh))
    dockets = sorted({r["docket"] for r in runs}, key=lambda d: [r["docket"] for r in runs].index(d))
    refs = {d: norm((RAW / "ref" / f"{d}.txt").read_text(encoding="utf-8")) for d in dockets}

    wer_rec, pooled, blocks = [], {}, []
    time_rec, times = [], {}
    for r in runs:
        d, s = r["docket"], r["speed"]
        hyp = norm((RAW / "hyp" / f"{d}_{s}.txt").read_text(encoding="utf-8"))
        o = jiwer.process_words(refs[d], hyp)
        n = o.hits + o.substitutions + o.deletions
        e = o.substitutions + o.deletions + o.insertions
        wer_rec.append([d, s, n, o.substitutions, o.deletions, o.insertions, e, f"{e / n:.6f}"])
        blocks += [[d, s] + b for b in block_counts(o, n)]
        p = pooled.setdefault(s, [0, 0, 0, 0, 0])
        for i, v in enumerate([n, o.substitutions, o.deletions, o.insertions, e]):
            p[i] += v
        prep, load, asr = float(r["prep_s"]), float(r["load_s"]), float(r["asr_s"])
        orig = float(r["orig_duration_s"])
        time_rec.append([d, s, f"{orig:.3f}", r["comp_duration_s"], f"{prep:.3f}", f"{load:.3f}", f"{asr:.3f}",
                         f"{prep + load + asr:.3f}", f"{(prep + load + asr) / orig:.5f}"])
        t = times.setdefault(s, [0.0, 0.0, 0.0, 0.0, 0.0, 0])
        for i, v in enumerate([orig, prep, load, asr, prep + load + asr]):
            t[i] += v
        t[5] += 1

    speeds = [s for s in SPEEDS if s in pooled]
    base_wer = pooled["1.0"][4] / pooled["1.0"][0]
    rows = []
    for s in speeds:
        n, sub, dele, ins, e = pooled[s]
        w = e / n
        rows.append([s, len(dockets), n, sub, dele, ins, e, f"{w:.6f}", f"{w / base_wer - 1:.6f}"])
    write(Path("data/D-002/derived/wer_by_recording.csv"),
          ["docket", "speed", "n_ref_words", "substitutions", "deletions", "insertions", "errors", "wer"], wer_rec)
    blocks.sort(key=lambda r: (dockets.index(r[0]), float(r[1]), r[2]))
    write(Path("data/D-002/derived/wer_blocks.csv"), ["docket", "speed"] + BLOCK_HEADER, blocks)
    write(Path("data/D-002/derived/wer_by_speed.csv"),
          ["speed", "n_recordings", "n_ref_words", "substitutions", "deletions", "insertions", "errors", "wer",
           "wer_rel_increase"], rows)

    base_t = times["1.0"][4]
    rows = []
    for s in speeds:
        orig, prep, load, asr, total, k = times[s]
        rows.append([s, k, f"{orig:.3f}", f"{prep:.3f}", f"{load:.3f}", f"{asr:.3f}", f"{total:.3f}",
                     f"{total / orig:.5f}", f"{1 - total / base_t:.6f}"])
    write(Path("data/D-003/derived/time_by_recording.csv"),
          ["docket", "speed", "orig_duration_s", "comp_duration_s", "prep_s", "load_s", "asr_s", "total_s", "rtf_orig"],
          time_rec)
    write(Path("data/D-003/derived/time_by_speed.csv"),
          ["speed", "n_recordings", "orig_duration_s", "prep_s", "load_s", "asr_s", "total_s", "rtf_orig", "time_saved"],
          rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
