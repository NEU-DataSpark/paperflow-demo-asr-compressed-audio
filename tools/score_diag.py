#!/usr/bin/env python3
"""Build the derived tables of D-011 (encoder calls and component times without per-call synchronization),
D-012 (temperature-fallback decodes counted), D-013 (tempo-change timing with a record of the node load) and D-014
(the rows of every encoder call).

Run from the study root:
  uv run --no-project --with transformers==5.19.0 --with jiwer==4.0.0 python tools/score_diag.py

WER is computed exactly as in tools/score_revision.py (Whisper English text normalizer, jiwer alignment).

D-011  derived/trace_by_config.csv   per method, speed factor and pass, summed over the 3 recordings
       derived/callers_by_config.csv encoder calls and rows per caller chain, summed over the recordings
       derived/hyp_identity.csv      whether each hypothesis equals the plain pass and the D-008 round-1 run
D-012  derived/fallback_by_config.csv per variant and speed factor, summed over the recordings, with pooled WER
       derived/hyp_identity.csv      whether each hypothesis equals the D-009 (fallback) or D-008 round-1
                                     (default) hypothesis of the same setting
D-013  derived/tempo_by_config.csv   per node, as D-005 in tools/score_followup.py (median over the repetitions,
                                     summed over the recordings; prep_saved against 1 segment at the same speed)
       derived/load_by_node.csv      the node load sampled during each job
D-014  derived/encoder_calls_by_config.csv per method and speed factor, summed over the recordings: chunks, batches
                                     of 16 they make, encoder calls, rows encoded, rows per chunk, calls with a
                                     full batch, encoder time and time per row
       derived/hyp_identity.csv      whether each hypothesis equals the D-008 round-1 run
"""
from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

import jiwer
from score_followup import D001, RECORDINGS, read, write
from score_revision import COUNT_HEADER, counts, pooled, ref_words
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

METHODS = {"seq": "sequential", "b16": "chunked b16"}


def SPEED(s: str) -> float:
    return float(s)


def same_text(a: Path, b: Path) -> str:
    if not b.exists():
        return ""
    return "yes" if a.read_text(encoding="utf-8").strip() == b.read_text(encoding="utf-8").strip() else "no"


def d011() -> None:
    base = Path("data/D-011")
    runs = read(base / "raw" / "trace.csv")
    sums: dict[tuple, dict] = {}
    num = ["chunks", "asr_s", "encoder_calls", "encoder_rows", "encoder_s", "decoder_calls", "decoder_rows", "decoder_s",
           "other_s", "n_hyp_words"]
    for r in runs:
        k = (r["method"], r["speed"], r["pass"])
        acc = sums.setdefault(k, {"recordings": 0} | {c: 0.0 for c in num})
        acc["recordings"] += 1
        for c in num:
            acc[c] += float(r[c]) if r.get(c) not in (None, "") else 0.0
    rows = []
    for (m, s, p), a in sorted(sums.items(), key=lambda kv: (list(METHODS).index(kv[0][0]), SPEED(kv[0][1]),
                                                             ["plain", "events", "sync"].index(kv[0][2]))):
        timed = p != "plain"
        rows.append([METHODS[m], s, p, a["recordings"], int(a["chunks"]), f"{a['asr_s']:.3f}"]
                    + ([int(a["encoder_calls"]), int(a["encoder_rows"]) if p == "events" else "", f"{a['encoder_s']:.3f}",
                        int(a["decoder_calls"]), int(a["decoder_rows"]), f"{a['decoder_s']:.3f}", f"{a['other_s']:.3f}",
                        f"{a['encoder_s'] / a['asr_s']:.4f}", f"{a['decoder_s'] / a['asr_s']:.4f}"]
                       if timed else [""] * 9)
                    + [int(a["n_hyp_words"])])
    write(base / "derived" / "trace_by_config.csv",
          ["method", "speed", "pass", "recordings", "chunks", "asr_s", "encoder_calls", "encoder_rows", "encoder_s",
           "decoder_calls", "decoder_rows", "decoder_s", "other_s", "encoder_share", "decoder_share", "n_hyp_words"],
          rows)
    by_run = {r["run_id"]: r for r in runs}
    callers: dict[tuple, list] = {}
    for c in read(base / "raw" / "callers.csv"):
        r = by_run[c["run_id"]]
        acc = callers.setdefault((r["method"], r["speed"], c["caller"]), [0, 0])
        acc[0] += int(c["calls"])
        acc[1] += int(c["rows"])
    write(base / "derived" / "callers_by_config.csv", ["method", "speed", "caller", "encoder_calls", "encoder_rows"],
          [[METHODS[m], s, c, n, rows_] for (m, s, c), (n, rows_) in
           sorted(callers.items(), key=lambda kv: (list(METHODS).index(kv[0][0]), SPEED(kv[0][1]), kv[0][2]))])
    out = []
    hyp = base / "raw" / "hyp"
    for r in sorted(runs, key=lambda r: (r["method"], RECORDINGS.index(r["docket"]), SPEED(r["speed"]), r["pass"])):
        tail = f"{r['method']}_{r['docket']}_{r['speed']}"
        out.append([r["run_id"], METHODS[r["method"]], r["docket"], r["speed"], r["pass"],
                    same_text(hyp / f"{r['run_id']}.txt", hyp / f"plain_{tail}.txt"),
                    same_text(hyp / f"{r['run_id']}.txt", Path("data/D-008/raw/hyp") / f"r1_{tail}.txt")])
    write(base / "derived" / "hyp_identity.csv",
          ["run_id", "method", "docket", "speed", "pass", "same_as_plain_pass", "same_as_d008_round1"], out)


def d012(norm) -> None:
    base = Path("data/D-012")
    runs = read(base / "raw" / "fallback.csv")
    refs = {d: ref_words(norm, d) for d in RECORDINGS}
    num = ["asr_s", "windows", "windows_failed_at_0", "decodes", "final_temp_0", "final_temp_above_0", "failed_ratio",
           "failed_logprob", "failed_both", "still_failing_at_1.0"]
    groups: dict[tuple, list] = collections.defaultdict(list)
    ident = []
    for r in sorted(runs, key=lambda r: (r["variant"], RECORDINGS.index(r["docket"]), SPEED(r["speed"]))):
        h = base / "raw" / "hyp" / f"{r['run_id']}.txt"
        o = jiwer.process_words(refs[r["docket"]], norm(h.read_text(encoding="utf-8")))
        groups[(r["variant"], r["speed"])].append((r, counts(o)))
        other = (Path("data/D-009/raw/hyp") / f"fb_{r['docket']}_{r['speed']}.txt" if r["variant"] == "fallback"
                 else Path("data/D-008/raw/hyp") / f"r1_seq_{r['docket']}_{r['speed']}.txt")
        ident.append([r["run_id"], r["variant"], r["docket"], r["speed"], same_text(h, other)])
    rows = []
    for (v, s), g in sorted(groups.items(), key=lambda kv: (kv[0][0] != "default", SPEED(kv[0][1]))):
        tot = {c: sum(float(r[c]) for r, _ in g) for c in num}
        rows.append([v, s, len(g), f"{tot['asr_s']:.3f}"] + [int(tot[c]) for c in num[1:]]
                    + pooled([c for _, c in g]))
    write(base / "derived" / "fallback_by_config.csv",
          ["variant", "speed", "recordings", "asr_s"] + num[1:] + COUNT_HEADER, rows)
    write(base / "derived" / "hyp_identity.csv", ["run_id", "variant", "docket", "speed", "same_as_earlier_run"], ident)


def d013() -> None:
    base = Path("data/D-013")
    rows, loads = [], []
    for node_dir in sorted(p for p in (base / "raw").iterdir() if (p / "runs.csv").exists()):
        node = node_dir.name
        per: dict[tuple, list] = collections.defaultdict(list)
        for r in read(node_dir / "runs.csv"):
            per[(r["docket"], r["speed"], int(r["segments"]))].append(float(r["wall_s"]))
        med = {k: statistics.median(v) for k, v in per.items()}
        for s in sorted({k[1] for k in med}, key=float):
            single = sum(med[(d, s, 1)] for d in RECORDINGS)
            for n in sorted({k[2] for k in med}):
                wall = sum(med[(d, s, n)] for d in RECORDINGS)
                rows.append([node, s, n, len(per[(RECORDINGS[0], s, n)]), f"{wall:.4f}", f"{1 - wall / single:.6f}"])
        for f in sorted((node_dir / "job").glob("load-*.csv")):
            job = f.stem.split("-", 1)[1]
            samples = read(f)
            def col(c, samples=samples):
                return [float(x[c]) for x in samples if x[c] not in ("", None)]

            # node-<job>.csv: stage,utc,<scontrol fields>; the fields hold commas, so split the line by hand
            lines = (node_dir / "job" / f"node-{job}.csv").read_text().splitlines()[1:]
            alloc = {st: dict(kv.split("=", 1) for kv in v.split(",") if "=" in kv)
                     for st, _, v in (ln.split(",", 2) for ln in lines if ln)}
            loads.append([node, job, len(samples), f"{statistics.median(col('load1')):.2f}", f"{min(col('load1')):.2f}",
                          f"{max(col('load1')):.2f}", f"{statistics.median(col('running')):.0f}",
                          f"{statistics.median(col('mhz_job_cores')):.0f}", f"{statistics.median(col('mhz_all_cores')):.0f}",
                          alloc.get("start", {}).get("CPUAlloc", ""), alloc.get("end", {}).get("CPUAlloc", ""),
                          alloc.get("start", {}).get("CPUTot", "")])
    write(base / "derived" / "tempo_by_config.csv",
          ["node", "speed", "segments", "reps", "prep_wall_s", "prep_saved"], rows)
    write(base / "derived" / "load_by_node.csv",
          ["node", "job", "samples", "load1_median", "load1_min", "load1_max", "running_median", "mhz_job_cores_median",
           "mhz_all_cores_median", "cpu_alloc_start", "cpu_alloc_end", "cpu_total"], loads)


def d014() -> None:
    """Every encoder call: how many audio windows (rows) it encoded, against the chunks the pipeline cut."""
    base = Path("data/D-014")
    runs = read(base / "raw" / "trace.csv")
    calls: dict[str, list] = collections.defaultdict(list)
    for c in read(base / "raw" / "enc_calls.csv"):
        calls[c["run_id"]].append(c)
    groups: dict[tuple, list] = collections.defaultdict(list)
    for r in runs:
        groups[(r["method"], r["speed"])].append(r)
    rows, ident = [], []
    for (m, s), g in sorted(groups.items(), key=lambda kv: (list(METHODS).index(kv[0][0]), SPEED(kv[0][1]))):
        cs = [c for r in g for c in calls[r["run_id"]]]
        chunks = sum(int(r["chunks"]) for r in g)
        batches = sum(-(-int(r["chunks"]) // 16) for r in g) if m == "b16" else ""
        windows = sum(float(r["comp_duration_s"]) / 30 for r in g)
        n_rows = sum(int(c["rows"]) for c in cs)
        enc_ms = sum(float(c["encoder_ms"]) for c in cs)
        rows.append([METHODS[m], s, len(g), chunks, batches, f"{windows:.1f}", len(cs), n_rows,
                     f"{n_rows / chunks:.3f}" if m == "b16" else "", sum(1 for c in cs if int(c["rows"]) == 16),
                     max(int(c["frames"]) for c in cs), f"{enc_ms / 1000:.3f}", f"{enc_ms / n_rows:.2f}",
                     f"{sum(float(r['asr_s']) for r in g):.3f}"])
        for r in g:
            tail = f"{r['method']}_{r['docket']}_{r['speed']}"
            ident.append([r["run_id"], METHODS[m], r["docket"], s,
                          same_text(base / "raw" / "hyp" / f"{r['run_id']}.txt",
                                    Path("data/D-008/raw/hyp") / f"r1_{tail}.txt")])
    write(base / "derived" / "encoder_calls_by_config.csv",
          ["method", "speed", "recordings", "chunks", "batches_of_16", "audio_30s_windows", "encoder_calls",
           "encoder_rows", "rows_per_chunk", "calls_with_16_rows", "max_frames", "encoder_s", "ms_per_row", "asr_s"],
          rows)
    write(base / "derived" / "hyp_identity.csv", ["run_id", "method", "docket", "speed", "same_as_d008_round1"],
          ident)


def main() -> None:
    norm = EnglishTextNormalizer(json.loads((D001 / "model" / "normalizer.json").read_text()))
    for name, raw, fn in (("D-011", "raw/trace.csv", d011), ("D-012", "raw/fallback.csv", lambda: d012(norm)),
                          ("D-013", "raw", d013), ("D-014", "raw/enc_calls.csv", d014)):
        if (Path("data") / name / raw).exists():
            fn()
            print(f"{name}: derived tables written")
        else:
            print(f"{name}: no {raw} yet, skipped")


if __name__ == "__main__":
    main()
