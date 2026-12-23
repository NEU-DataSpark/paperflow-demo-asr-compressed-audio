#!/usr/bin/env python3
"""Build the derived tables of D-008 (decoding methods timed in the same jobs), D-009 (decoding robustness) and
D-010 (tempo-change timing with 15 rounds).

Run from the study root:
  uv run --no-project --with transformers==5.19.0 --with jiwer==4.0.0 python tools/score_revision.py

WER is computed exactly as in tools/score.py: the references of D-001 (raw/ref/<docket>.txt) and the hypotheses
are normalized with the Whisper English text normalizer (D-001 raw/model/normalizer.json) and aligned with jiwer.
repeated_insertions counts inserted words that repeat nearby recognized text (tools/repeats.py).

D-008  derived/wer_by_run.csv          S, D, I, repeated insertions and WER of every run; same_as_round1 says
                                       whether the hypothesis is identical to the round-1 hypothesis
       derived/wer_blocks.csv          word errors per 200-word block of the round-1 runs (tools/wer_blocks.py)
       derived/time_by_config.csv      per method and speed: the median over the rounds of each recording,
                                       summed over the recordings; time_saved against the same method at 1.0x,
                                       time_saved_vs_seq against sequential decoding at 1.0x
       derived/components_by_config.csv  the profiled pass, summed over the recordings
       derived/insertions_by_join.csv  inserted words of the round-1 runs by distance to the nearest nominal join
                                       point of chunked decoding (20i + 25 s of the decoded audio)
D-009  derived/wer_by_run.csv, derived/wer_by_setting.csv (pooled over the recordings)
D-010  derived/tempo_by_recording.csv, derived/tempo_by_config.csv, as D-005 in tools/score_followup.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import jiwer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from repeats import insertion_spans, join_distance
from score_followup import D001, RECORDINGS, read, write
from wer_blocks import HEADER as BLOCK_HEADER, block_counts

METHOD_ORDER = ["seq", "b16", "b64"]
COUNT_HEADER = ["n_ref_words", "substitutions", "deletions", "insertions", "repeated_insertions", "errors", "wer"]
# Distance bands (s) to the nearest nominal join point. Each band covers a fixed share of the decoded audio after
# the first 15 s, so the share of inserted words in a band can be compared with the share of time it covers.
BANDS = [(0.0, 2.5), (2.5, 5.0), (5.0, 7.5), (7.5, 10.0)]


def ref_words(norm, docket: str) -> str:
    return norm((D001 / "ref" / f"{docket}.txt").read_text(encoding="utf-8"))


def counts(output) -> list:
    n = output.hits + output.substitutions + output.deletions
    rep = sum(b - a for a, b, r in insertion_spans(output) if r)
    e = output.substitutions + output.deletions + output.insertions
    return [n, output.substitutions, output.deletions, output.insertions, rep, e, f"{e / n:.6f}"]


def pooled(rows: list[list]) -> list:
    c = [sum(int(r[i]) for r in rows) for i in range(6)]
    return c + [f"{c[5] / c[0]:.6f}"]


def timed_words(norm, segments: list[dict], end_s: float) -> tuple[list[str], list[float]]:
    """Hypothesis words of the timestamped segments, each normalized on its own, with a time per word spread
    evenly over its segment. A segment without an end time ends at the next segment or at the end of the audio."""
    words, times = [], []
    for i, seg in enumerate(segments):
        t = seg["t"] + [None, None]
        start = t[0] if t[0] is not None else (times[-1] if times else 0.0)
        end = t[1] if t[1] is not None else (segments[i + 1]["t"][0] if i + 1 < len(segments) and segments[i + 1]["t"] else end_s)
        w = norm(seg["text"]).split()
        words += w
        times += [start + (k + 0.5) / len(w) * (end - start) for k in range(len(w))]
    return words, times


def d008(norm) -> None:
    base = Path("data/D-008")
    runs = read(base / "raw" / "runs.csv")
    refs = {d: ref_words(norm, d) for d in RECORDINGS}
    first = {}
    for r in runs:
        if r["rep"] == "1":
            first[(r["method"], r["docket"], r["speed"])] = (base / "raw" / "hyp" / f"{r['run_id']}.txt").read_text(encoding="utf-8")
    key = lambda r: (int(r["rep"]), METHOD_ORDER.index(r["method"]), RECORDINGS.index(r["docket"]), float(r["speed"]))
    rows, blocks = [], []
    for r in sorted(runs, key=key):
        text = (base / "raw" / "hyp" / f"{r['run_id']}.txt").read_text(encoding="utf-8")
        o = jiwer.process_words(refs[r["docket"]], norm(text))
        c = counts(o)
        same = text == first.get((r["method"], r["docket"], r["speed"]))
        rows.append([r["run_id"], r["rep"], r["method"], r["docket"], r["speed"]] + c + [r["n_hyp_words"], int(same)])
        if r["rep"] == "1":
            blocks += [[r["method"], r["docket"], r["speed"]] + b for b in block_counts(o, c[0])]
    write(base / "derived" / "wer_by_run.csv",
          ["run_id", "rep", "method", "docket", "speed"] + COUNT_HEADER + ["n_hyp_words", "same_as_round1"], rows)
    write(base / "derived" / "wer_blocks.csv", ["method", "docket", "speed"] + BLOCK_HEADER, blocks)

    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["method"], r["speed"], r["docket"]), []).append(r)
    med = {k: [statistics.median(float(r[f]) for r in v) for f in ("prep_s", "asr_s", "total_s")] for k, v in groups.items()}
    rounds = sorted({r["rep"] for r in runs}, key=int)
    total = {}
    for (m, s, d), v in med.items():
        t = total.setdefault((m, s), [0.0, 0.0, 0.0])
        for i in range(3):
            t[i] += v[i]
    out = []
    for m, s in sorted(total, key=lambda k: (METHOD_ORDER.index(k[0]), float(k[1]))):
        p, a, t = total[(m, s)]
        out.append([m, s, len(rounds), len(RECORDINGS), f"{p:.3f}", f"{a:.3f}", f"{t:.3f}",
                    f"{1 - t / total[(m, '1.0')][2]:.6f}", f"{1 - t / total[('seq', '1.0')][2]:.6f}"])
    write(base / "derived" / "time_by_config.csv",
          ["method", "speed", "rounds", "n_recordings", "prep_s", "asr_s", "total_s", "time_saved", "time_saved_vs_seq"], out)

    comp_path = base / "raw" / "components.csv"
    if comp_path.exists():
        fields = ["comp_duration_s", "asr_s", "encoder_s", "decoder_s", "other_s"]
        ints = ["encoder_calls", "decoder_calls", "decoder_rows", "n_hyp_words"]
        agg: dict[tuple, list] = {}
        for r in read(comp_path):
            a = agg.setdefault((r["method"], r["speed"]), [0.0] * len(fields) + [0] * len(ints))
            for i, f in enumerate(fields):
                a[i] += float(r[f])
            for i, f in enumerate(ints):
                a[len(fields) + i] += int(r[f])
        out = []
        for m, s in sorted(agg, key=lambda k: (METHOD_ORDER.index(k[0]), float(k[1]))):
            a = agg[(m, s)]
            out.append([m, s, len(RECORDINGS)] + [f"{x:.3f}" for x in a[:len(fields)]] + a[len(fields):])
        write(base / "derived" / "components_by_config.csv", ["method", "speed", "n_recordings"] + fields + ints, out)

    # Where the inserted words of the round-1 runs lie relative to the nominal join points.
    out = []
    for r in sorted((r for r in runs if r["rep"] == "1"), key=key):
        segments = json.loads((base / "raw" / "hyp" / f"{r['run_id']}.json").read_text(encoding="utf-8"))
        words, times = timed_words(norm, segments, float(r["comp_duration_s"]))
        o = jiwer.process_words(refs[r["docket"]], " ".join(words))
        tally = [[0, 0] for _ in BANDS]
        for a, b, rep in insertion_spans(o):
            for k in range(a, b):
                if times[k] < 15.0:
                    continue
                band = next(i for i, (lo, hi) in enumerate(BANDS) if join_distance(times[k]) <= hi)
                tally[band][0] += 1
                tally[band][1] += int(rep)
        for (lo, hi), (n, rep) in zip(BANDS, tally):
            out.append([r["method"], r["docket"], r["speed"], f"{lo:g}", f"{hi:g}", f"{(hi - lo) / 10:.2f}", n, rep])
    write(base / "derived" / "insertions_by_join.csv",
          ["method", "docket", "speed", "distance_from_s", "distance_to_s", "time_share", "inserted_words",
           "repeated_inserted_words"], out)


def d009(norm) -> None:
    base = Path("data/D-009")
    runs = read(base / "raw" / "runs.csv")
    refs = {d: ref_words(norm, d) for d in RECORDINGS}
    rows = []
    key = lambda r: (r["variant"], int(r["offset_ms"]), RECORDINGS.index(r["docket"]), float(r["speed"]))
    for r in sorted(runs, key=key):
        o = jiwer.process_words(refs[r["docket"]], norm((base / "raw" / "hyp" / f"{r['run_id']}.txt").read_text(encoding="utf-8")))
        rows.append([r["run_id"], r["variant"], r["offset_ms"], r["docket"], r["speed"]] + counts(o) + [r["n_hyp_words"]])
    write(base / "derived" / "wer_by_run.csv", ["run_id", "variant", "offset_ms", "docket", "speed"] + COUNT_HEADER + ["n_hyp_words"], rows)
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r[1], r[2], r[4]), []).append(r[5:12])
    out = [[v, o, s, len(g)] + pooled(g) for (v, o, s), g in sorted(groups.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), float(kv[0][2])))]
    write(base / "derived" / "wer_by_setting.csv", ["variant", "offset_ms", "speed", "n_recordings"] + COUNT_HEADER, out)


def d010() -> None:
    base = Path("data/D-010")
    runs = read(base / "raw" / "runs.csv")
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["docket"], r["speed"], int(r["segments"])), []).append(r)
    per_rec, rows = {}, []
    for (d, s, n), rs in sorted(groups.items(), key=lambda kv: (RECORDINGS.index(kv[0][0]), float(kv[0][1]), kv[0][2])):
        walls = [float(r["wall_s"]) for r in rs]
        out = {int(r["out_samples"]) for r in rs}
        assert len(out) == 1, f"output length differs between repetitions: {d} {s} {n}"
        per_rec[(d, s, n)] = (statistics.median(walls), out.pop())
        rows.append([d, s, n, len(walls), f"{per_rec[(d, s, n)][0]:.4f}", f"{min(walls):.4f}", f"{max(walls):.4f}", per_rec[(d, s, n)][1]])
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


def main() -> None:
    norm = EnglishTextNormalizer(json.loads((D001 / "model" / "normalizer.json").read_text()))
    for name, fn in (("D-008", lambda: d008(norm)), ("D-009", lambda: d009(norm)), ("D-010", d010)):
        if (Path("data") / name / "raw" / "runs.csv").exists():
            fn()
            print(f"{name}: derived tables written")
        else:
            print(f"{name}: no raw/runs.csv yet, skipped")


if __name__ == "__main__":
    main()
