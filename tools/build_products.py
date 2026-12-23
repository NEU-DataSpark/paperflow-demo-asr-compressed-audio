#!/usr/bin/env python3
"""Build the product tables P-001 to P-004 from the derived dataset tables.

Only the standard library is used. Run from the study root:

    python3 tools/build_products.py

It writes products/P-00J/data.csv for P-001 to P-004 (a product whose input tables do not exist yet is
skipped). The envelopes (product.json) are written by hand and sealed with `paperflow seal P-00J`.

Intervals follow rules/bootstrap-interval.yaml, whose params are read from that file: a stratified paired block
bootstrap of pooled WER over derived/wer_blocks.csv (P-001, P-003, P-004) and a bootstrap of the timing
repetitions of D-005 for prep_saved (P-003). Every interval is the percentile interval of the resampled statistic.
"""
import csv
import random
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULE = "rules/bootstrap-interval.yaml"


def read(path):
    with open(ROOT / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, header, rows):
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    with open(ROOT / path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def rule_params():
    """Read the flat `params` block of the interval rule (standard library only, so no YAML parser)."""
    text = (ROOT / RULE).read_text(encoding="utf-8")
    block = re.search(r"^params:\n((?:  \S.*\n)+)", text, re.M)
    params = dict(re.findall(r"^  (\w+): (\S+)$", block.group(1), re.M)) if block else {}
    need = {"confidence_level", "resamples", "seed", "block_words", "interval"}
    if not need <= set(params) or params["interval"] != "percentile":
        raise SystemExit(f"{RULE}: params must hold {sorted(need)} with interval: percentile")
    return {"level": float(params["confidence_level"]), "resamples": int(params["resamples"]),
            "seed": int(params["seed"]), "block_words": int(params["block_words"])}


def quantile(values, q):
    """Quantile with linear interpolation between order statistics."""
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def bounds(values, level):
    return quantile(values, (1 - level) / 2), quantile(values, (1 + level) / 2)


def wer_intervals(path, by, base):
    """Paired stratified block bootstrap of pooled WER. Returns {condition: {name: (low, high)}} for the pooled WER,
    the relative increase over the base condition and the difference to it in percentage points."""
    prm = rule_params()
    rows = read(path)
    recs = sorted({r["docket"] for r in rows})
    conds = sorted({r[by] for r in rows}, key=float)
    n, err = {}, {}
    for r in rows:
        key = (r["docket"], int(r["block"]))
        words = int(r["n_ref_words"])
        if n.setdefault(key, words) != words:
            raise SystemExit(f"{path}: block {key} has different word counts between conditions")
        if words > prm["block_words"]:
            raise SystemExit(f"{path}: block {key} is longer than block_words {prm['block_words']}")
        err[(r[by],) + key] = int(r["errors"])
    blocks = {d: sorted(b for (dd, b) in n if dd == d) for d in recs}
    for c in conds:
        for d in recs:
            for b in blocks[d]:
                if (c, d, b) not in err:
                    raise SystemExit(f"{path}: block {d}/{b} is missing for {by} {c}")
    rng = random.Random(prm["seed"])
    draws = {c: {"wer": [], "rel": [], "diff": []} for c in conds}
    for _ in range(prm["resamples"]):
        picked = [(d, b) for d in recs for b in rng.choices(blocks[d], k=len(blocks[d]))]
        words = sum(n[k] for k in picked)
        wer = {c: sum(err[(c,) + k] for k in picked) / words for c in conds}
        for c in conds:
            draws[c]["wer"].append(wer[c])
            draws[c]["rel"].append(wer[c] / wer[base] - 1)
            draws[c]["diff"].append((wer[c] - wer[base]) * 100)
    return {c: {k: bounds(v, prm["level"]) for k, v in draws[c].items()} for c in conds}


def prep_saved_intervals():
    """Bootstrap of the D-005 timing repetitions: {(speed, segments): (low, high)} of prep_saved."""
    prm = rule_params()
    walls = {}
    for r in read("data/D-005/raw/runs.csv"):
        walls.setdefault((r["docket"], r["speed"], r["segments"]), []).append(float(r["wall_s"]))
    recs = sorted({k[0] for k in walls})
    configs = sorted({k[1:] for k in walls}, key=lambda k: (float(k[0]), int(k[1])))
    rng = random.Random(prm["seed"])
    draws = {k: [] for k in configs}
    for _ in range(prm["resamples"]):
        med = {k: statistics.median(rng.choices(v, k=len(v))) for k, v in sorted(walls.items())}
        for s, seg in configs:
            single = sum(med[(d, s, "1")] for d in recs)
            draws[(s, seg)].append(1 - sum(med[(d, s, seg)] for d in recs) / single)
    return {k: bounds(v, prm["level"]) for k, v in draws.items()}


def fmt(x, digits=6):
    return f"{x:.{digits}f}"


def p001():
    wer = {r["speed"]: r for r in read("data/D-002/derived/wer_by_speed.csv")}
    tim = {r["speed"]: r for r in read("data/D-003/derived/time_by_speed.csv")}
    if set(wer) != set(tim):
        raise SystemExit(f"speed factors differ: {sorted(wer)} vs {sorted(tim)}")
    ci = wer_intervals("data/D-002/derived/wer_blocks.csv", "speed", "1.0")
    header = ["speed", "wer", "wer_low", "wer_high", "wer_rel_increase", "wer_rel_increase_low",
              "wer_rel_increase_high", "time_saved", "errors", "n_ref_words", "prep_s", "asr_s", "total_s"]
    rows = []
    for s in sorted(wer, key=float):
        w, t, c = wer[s], tim[s], ci[s]
        rows.append([s, w["wer"], fmt(c["wer"][0]), fmt(c["wer"][1]), w["wer_rel_increase"], fmt(c["rel"][0]),
                     fmt(c["rel"][1]), t["time_saved"], w["errors"], w["n_ref_words"], t["prep_s"], t["asr_s"],
                     t["total_s"]])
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
    t_ci = prep_saved_intervals()
    w_ci = wer_intervals("data/D-006/derived/wer_blocks.csv", "segments", "1")
    header = ["speed", "segments", "prep_wall_s", "prep_saved", "prep_saved_low", "prep_saved_high", "extra_out_ms",
              "wer", "wer_abs_diff_points", "wer_diff_points", "wer_diff_points_low", "wer_diff_points_high"]
    rows = []
    for r in tempo:
        w = wer.get((r["speed"], r["segments"]))
        t = t_ci[(r["speed"], r["segments"])]
        row = [r["speed"], r["segments"], r["prep_wall_s"], r["prep_saved"], fmt(t[0]), fmt(t[1]), r["extra_out_ms"]]
        if w:
            c = w_ci[r["segments"]]["diff"]
            diff = (float(w["wer"]) - float(wer[(r["speed"], "1")]["wer"])) * 100
            row += [w["wer"], w["wer_abs_diff_points"], fmt(diff, 4), fmt(c[0], 4), fmt(c[1], 4)]
        else:
            row += ["", "", "", "", ""]
        rows.append(row)
    write("products/P-003/data.csv", header, rows)


def p004():
    wer = {r["speed"]: r for r in read("data/D-007/derived/wer_by_speed.csv")}
    tim = {r["speed"]: r for r in read("data/D-007/derived/time_by_speed.csv")}
    seq = {r["speed"]: r for r in read("data/D-002/derived/wer_by_speed.csv")}
    seq_t = {r["speed"]: r for r in read("data/D-003/derived/time_by_speed.csv")}
    ci = wer_intervals("data/D-007/derived/wer_blocks.csv", "speed", "1.0")
    header = ["speed", "wer", "wer_low", "wer_high", "wer_rel_increase", "wer_rel_increase_low",
              "wer_rel_increase_high", "time_saved", "prep_s", "asr_s", "total_s", "wer_sequential",
              "total_s_sequential"]
    rows = []
    for s in sorted(wer, key=float):
        w, t, c = wer[s], tim[s], ci[s]
        rows.append([s, w["wer"], fmt(c["wer"][0]), fmt(c["wer"][1]), w["wer_rel_increase"], fmt(c["rel"][0]),
                     fmt(c["rel"][1]), t["time_saved"], t["prep_s"], t["asr_s"], t["total_s"], seq[s]["wer"],
                     seq_t[s]["total_s"]])
    write("products/P-004/data.csv", header, rows)


if __name__ == "__main__":
    for fn, needs in ((p001, "data/D-003/derived/time_by_speed.csv"), (p002, "data/D-004/derived/baseline.csv"),
                      (p003, "data/D-006/derived/wer_by_segments.csv"), (p004, "data/D-007/derived/time_by_speed.csv")):
        if (ROOT / needs).exists():
            fn()
            print(f"{fn.__name__}: written")
        else:
            print(f"{fn.__name__}: skipped, {needs} missing")
