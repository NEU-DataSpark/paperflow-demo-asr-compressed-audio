#!/usr/bin/env python3
"""Build the product tables P-001 to P-004 from the derived dataset tables.

Only the standard library is used. Run from the study root:

    python3 tools/build_products.py

It writes products/P-00J/data.csv for P-001 to P-004 (a product whose input tables do not exist yet is
skipped). The envelopes (product.json) are written by hand and sealed with `paperflow seal P-00J`.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    with open(ROOT / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, header, rows):
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    with open(ROOT / path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def p001():
    wer = {r["speed"]: r for r in read("data/D-002/derived/wer_by_speed.csv")}
    tim = {r["speed"]: r for r in read("data/D-003/derived/time_by_speed.csv")}
    if set(wer) != set(tim):
        raise SystemExit(f"speed factors differ: {sorted(wer)} vs {sorted(tim)}")
    header = ["speed", "wer", "wer_rel_increase", "time_saved", "errors", "n_ref_words",
              "prep_s", "asr_s", "total_s"]
    rows = []
    for s in sorted(wer, key=float):
        w, t = wer[s], tim[s]
        rows.append([s, w["wer"], w["wer_rel_increase"], t["time_saved"], w["errors"],
                     w["n_ref_words"], t["prep_s"], t["asr_s"], t["total_s"]])
    write("products/P-001/data.csv", header, rows)


def p002():
    ours = [r for r in read("data/D-002/derived/wer_by_recording.csv") if r["speed"] == "1.0"]
    pooled = next(r for r in read("data/D-002/derived/wer_by_speed.csv") if r["speed"] == "1.0")
    base = {r["recording"]: r for r in read("data/D-004/derived/baseline.csv")}
    header = ["recording", "wer_this_study", "wer_baseline", "diff_points",
              "n_ref_words_this_study", "n_ref_words_baseline"]
    rows = []
    for r in sorted(ours, key=lambda r: r["docket"]) + [{"docket": "pooled", **pooled}]:
        b = base[r["docket"]]
        diff = (float(r["wer"]) - float(b["wer"])) * 100
        rows.append([r["docket"], r["wer"], b["wer"], f"{diff:.2f}", r["n_ref_words"], b["n_ref_words"]])
    write("products/P-002/data.csv", header, rows)


def p003():
    tempo = read("data/D-005/derived/tempo_by_config.csv")
    wer = {(r["speed"], r["segments"]): r for r in read("data/D-006/derived/wer_by_segments.csv")}
    header = ["speed", "segments", "prep_wall_s", "prep_saved", "extra_out_ms", "wer", "wer_abs_diff_points"]
    rows = []
    for r in tempo:
        w = wer.get((r["speed"], r["segments"]), {})
        rows.append([r["speed"], r["segments"], r["prep_wall_s"], r["prep_saved"], r["extra_out_ms"],
                     w.get("wer", ""), w.get("wer_abs_diff_points", "")])
    write("products/P-003/data.csv", header, rows)


def p004():
    wer = {r["speed"]: r for r in read("data/D-007/derived/wer_by_speed.csv")}
    tim = {r["speed"]: r for r in read("data/D-007/derived/time_by_speed.csv")}
    seq = {r["speed"]: r for r in read("data/D-002/derived/wer_by_speed.csv")}
    seq_t = {r["speed"]: r for r in read("data/D-003/derived/time_by_speed.csv")}
    header = ["speed", "wer", "wer_rel_increase", "time_saved", "prep_s", "asr_s", "total_s",
              "wer_sequential", "total_s_sequential"]
    rows = []
    for s in sorted(wer, key=float):
        w, t = wer[s], tim[s]
        rows.append([s, w["wer"], w["wer_rel_increase"], t["time_saved"], t["prep_s"], t["asr_s"], t["total_s"],
                     seq[s]["wer"], seq_t[s]["total_s"]])
    write("products/P-004/data.csv", header, rows)


if __name__ == "__main__":
    for fn, needs in ((p001, "data/D-003/derived/time_by_speed.csv"), (p002, "data/D-004/derived/baseline.csv"),
                      (p003, "data/D-006/derived/wer_by_segments.csv"), (p004, "data/D-007/derived/time_by_speed.csv")):
        if (ROOT / needs).exists():
            fn()
            print(f"{fn.__name__}: written")
        else:
            print(f"{fn.__name__}: skipped, {needs} missing")
