#!/usr/bin/env python3
"""Build the derived tables of D-005 (tempo-change timing), D-006 (WER of split audio) and D-007 (chunked decoding).

Run from the study root:
  uv run --no-project --with transformers==5.19.0 --with jiwer==4.0.0 python tools/score_followup.py

WER is computed exactly as in tools/score.py: the references of D-001 (raw/ref/<docket>.txt) and the hypotheses
are normalized with the Whisper English text normalizer (D-001 raw/model/normalizer.json) and aligned with jiwer;
pooled WER = total (S + D + I) / total reference words over the three recordings.

D-005  derived/tempo_by_recording.csv  median wall time over the repetitions per recording, speed and segments
       derived/tempo_by_config.csv     per speed and segments: the medians summed over the recordings
                                       (prep_wall_s), prep_saved = 1 - prep_wall_s / prep_wall_s with 1 segment,
                                       and extra_out_ms = output length minus the 1-segment output length, summed
wer_blocks.csv (D-006, D-007): word errors per block of 200 reference words (tools/wer_blocks.py), for the
       intervals of rules/wer-interval.yaml
D-006  derived/wer_by_recording.csv, derived/wer_by_segments.csv, derived/wer_blocks.csv
       wer_abs_diff_points = |pooled WER - pooled WER with 1 segment| x 100 (percentage points)
D-007  derived/wer_by_recording.csv, derived/wer_by_speed.csv (wer_rel_increase against 1.0x), derived/wer_blocks.csv,
       derived/time_by_recording.csv, derived/time_by_speed.csv (time_saved = 1 - total_s / total_s at 1.0x)
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import jiwer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from wer_blocks import HEADER as BLOCK_HEADER, block_counts

D001 = Path("data/D-001/raw")
RECORDINGS = ["23-1345", "23-146", "23-824"]


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def d005() -> None:
    base = Path("data/D-005")
    runs = read(base / "raw" / "runs.csv")
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["docket"], r["speed"], int(r["segments"])), []).append(r)
    per_rec = {}
    rows = []
    for (d, s, n), rs in sorted(groups.items(), key=lambda kv: (RECORDINGS.index(kv[0][0]), float(kv[0][1]), kv[0][2])):
        walls = [float(r["wall_s"]) for r in rs]
        out = {int(r["out_samples"]) for r in rs}
        assert len(out) == 1, f"output length differs between repetitions: {d} {s} {n}"
        med = statistics.median(walls)
        per_rec[(d, s, n)] = (med, out.pop())
        rows.append([d, s, n, len(walls), f"{med:.4f}", f"{min(walls):.4f}", f"{max(walls):.4f}",
                     per_rec[(d, s, n)][1]])
    write(base / "derived" / "tempo_by_recording.csv",
          ["docket", "speed", "segments", "reps", "wall_median_s", "wall_min_s", "wall_max_s", "out_samples"], rows)
    rows = []
    for s in sorted({k[1] for k in per_rec}, key=float):
        single = sum(per_rec[(d, s, 1)][0] for d in RECORDINGS)
        for n in sorted({k[2] for k in per_rec}):
            wall = sum(per_rec[(d, s, n)][0] for d in RECORDINGS)
            extra = sum(per_rec[(d, s, n)][1] - per_rec[(d, s, 1)][1] for d in RECORDINGS) / 16000 * 1000
            rows.append([s, n, len(RECORDINGS), f"{wall:.4f}", f"{1 - wall / single:.6f}", f"{extra:.1f}"])
    write(base / "derived" / "tempo_by_config.csv",
          ["speed", "segments", "n_recordings", "prep_wall_s", "prep_saved", "extra_out_ms"], rows)


def score(norm, hyp_dir: Path, run_id: str, docket: str) -> tuple[list[int], list[list[int]]]:
    ref = norm((D001 / "ref" / f"{docket}.txt").read_text(encoding="utf-8"))
    hyp = norm((hyp_dir / f"{run_id}.txt").read_text(encoding="utf-8"))
    o = jiwer.process_words(ref, hyp)
    n = o.hits + o.substitutions + o.deletions
    return [n, o.substitutions, o.deletions, o.insertions, o.substitutions + o.deletions + o.insertions], block_counts(o, n)


def wer_tables(norm, base: Path, by: str) -> dict:
    runs = read(base / "raw" / "runs.csv")
    rec_rows, pooled, blocks = [], {}, []
    for r in sorted(runs, key=lambda r: (RECORDINGS.index(r["docket"]), float(r[by]))):
        c, bl = score(norm, base / "raw" / "hyp", r["run_id"], r["docket"])
        blocks += [[r["docket"], r[by]] + b for b in bl]
        rec_rows.append([r["docket"], r[by]] + c + [f"{c[4] / c[0]:.6f}"])
        p = pooled.setdefault(r[by], [0] * 5)
        for i, v in enumerate(c):
            p[i] += v
    write(base / "derived" / "wer_by_recording.csv",
          ["docket", by, "n_ref_words", "substitutions", "deletions", "insertions", "errors", "wer"], rec_rows)
    write(base / "derived" / "wer_blocks.csv", ["docket", by] + BLOCK_HEADER, blocks)
    return pooled


def d006(norm) -> None:
    base = Path("data/D-006")
    pooled = wer_tables(norm, base, "segments")
    w1 = pooled["1"][4] / pooled["1"][0]
    rows = []
    for n in sorted(pooled, key=int):
        c = pooled[n]
        w = c[4] / c[0]
        rows.append(["2.0", n, len(RECORDINGS)] + c + [f"{w:.6f}", f"{abs(w - w1) * 100:.4f}"])
    write(base / "derived" / "wer_by_segments.csv",
          ["speed", "segments", "n_recordings", "n_ref_words", "substitutions", "deletions", "insertions", "errors",
           "wer", "wer_abs_diff_points"], rows)


def d007(norm) -> None:
    base = Path("data/D-007")
    pooled = wer_tables(norm, base, "speed")
    w1 = pooled["1.0"][4] / pooled["1.0"][0]
    rows = []
    for s in sorted(pooled, key=float):
        c = pooled[s]
        w = c[4] / c[0]
        rows.append([s, len(RECORDINGS)] + c + [f"{w:.6f}", f"{w / w1 - 1:.6f}"])
    write(base / "derived" / "wer_by_speed.csv",
          ["speed", "n_recordings", "n_ref_words", "substitutions", "deletions", "insertions", "errors", "wer",
           "wer_rel_increase"], rows)
    runs = read(base / "raw" / "runs.csv")
    rec, tot = [], {}
    for r in sorted(runs, key=lambda r: (RECORDINGS.index(r["docket"]), float(r["speed"]))):
        v = [float(r[k]) for k in ("orig_duration_s", "prep_s", "load_s", "asr_s")]
        rec.append([r["docket"], r["speed"], f"{v[0]:.3f}", r["comp_duration_s"]] + [f"{x:.3f}" for x in v[1:]]
                   + [f"{sum(v[1:]):.3f}"])
        t = tot.setdefault(r["speed"], [0.0] * 4)
        for i, x in enumerate(v):
            t[i] += x
    write(base / "derived" / "time_by_recording.csv",
          ["docket", "speed", "orig_duration_s", "comp_duration_s", "prep_s", "load_s", "asr_s", "total_s"], rec)
    t1 = sum(tot["1.0"][1:])
    rows = []
    for s in sorted(tot, key=float):
        o, p, l, a = tot[s]
        rows.append([s, len(RECORDINGS), f"{o:.3f}", f"{p:.3f}", f"{l:.3f}", f"{a:.3f}", f"{p + l + a:.3f}",
                     f"{(p + l + a) / o:.5f}", f"{1 - (p + l + a) / t1:.6f}"])
    write(base / "derived" / "time_by_speed.csv",
          ["speed", "n_recordings", "orig_duration_s", "prep_s", "load_s", "asr_s", "total_s", "rtf_orig",
           "time_saved"], rows)


def main() -> None:
    norm = EnglishTextNormalizer(json.loads((D001 / "model" / "normalizer.json").read_text()))
    for name, fn in (("D-005", lambda: d005()), ("D-006", lambda: d006(norm)), ("D-007", lambda: d007(norm))):
        if (Path("data") / name / "raw" / "runs.csv").exists():
            fn()
            print(f"{name}: derived tables written")
        else:
            print(f"{name}: no raw/runs.csv yet, skipped")


if __name__ == "__main__":
    main()
