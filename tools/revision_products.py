#!/usr/bin/env python3
"""Build the context products P-005 to P-011 from the derived dataset tables.

Run from the study root (jiwer and the normalizer are needed for P-010 only):

    uv run --no-project --with transformers==5.19.0 --with jiwer==4.0.0 python tools/revision_products.py

It writes products/P-0JJ/data.csv; a product whose input tables do not exist yet is skipped. The envelopes are
written by hand and sealed with `paperflow seal P-0JJ`. These products answer no question and test no hypothesis:
they were added after the verdicts and are exploratory.

WER intervals follow rules/bootstrap-interval.yaml (tools/build_products.py, wer_intervals). Timing intervals over
repeated rounds follow rules/round-bootstrap.yaml: whole rounds are resampled, and every configuration of a
resample uses the same drawn rounds.
"""
import json
import random
import re
import statistics
import sys
import tempfile
from pathlib import Path

from build_products import ROOT, bounds, fmt, read, wer_intervals, write

ROUND_RULE = "rules/round-bootstrap.yaml"
RECORDINGS = ["23-1345", "23-146", "23-824"]
METHOD_ORDER = ["seq", "b16", "b64"]
METHOD_LABEL = {"seq": "sequential", "b16": "chunked b16", "b64": "chunked b64"}


def round_params():
    text = (ROOT / ROUND_RULE).read_text(encoding="utf-8")
    block = re.search(r"^params:\n((?:  \S.*\n)+)", text, re.M)
    params = dict(re.findall(r"^  (\w+): (\S+)$", block.group(1), re.M)) if block else {}
    if params.get("interval") != "percentile":
        raise SystemExit(f"{ROUND_RULE}: params must hold interval: percentile")
    return {"level": float(params["confidence_level"]), "resamples": int(params["resamples"]), "seed": int(params["seed"])}


def round_bootstrap(values, rounds, stats):
    """values: {(round, *key): seconds}. stats: {name: fn(median)} where median(*key) is the median over the drawn
    rounds summed by the caller. Returns {name: (low, high)}."""
    prm = round_params()
    rng = random.Random(prm["seed"])
    draws = {n: [] for n in stats}
    for _ in range(prm["resamples"]):
        picked = rng.choices(rounds, k=len(rounds))
        cache = {}

        def median(*key):
            if key not in cache:
                cache[key] = statistics.median(values[(r,) + key] for r in picked)
            return cache[key]

        for n, fn in stats.items():
            draws[n].append(fn(median))
    return {n: bounds(v, prm["level"]) for n, v in draws.items()}


def p005():
    """WER per recording and pooled by speed, sequential decoding: S, D, I, absolute and relative change."""
    rec = read("data/D-002/derived/wer_by_recording.csv")
    pooled = read("data/D-002/derived/wer_by_speed.csv")
    hyp = {(r["docket"], r["speed"]): int(r["n_hyp_words"]) for r in read("data/D-001/raw/runs.csv")}
    ci = wer_intervals("data/D-002/derived/wer_blocks.csv", "speed", "1.0")
    base = {r["docket"]: float(r["wer"]) for r in rec if r["speed"] == "1.0"}
    base["pooled"] = next(float(r["wer"]) for r in pooled if r["speed"] == "1.0")
    rows = []
    for r in pooled:
        r["docket"] = "pooled"
    for r in rec + pooled:
        d, s, w = r["docket"], r["speed"], float(r["wer"])
        n_hyp = sum(hyp[(x, s)] for x in RECORDINGS) if d == "pooled" else hyp[(d, s)]
        low, high = (fmt(ci[s]["diff"][0], 4), fmt(ci[s]["diff"][1], 4)) if d == "pooled" else ("", "")
        rows.append([d, s, r["n_ref_words"], n_hyp, r["substitutions"], r["deletions"], r["insertions"], r["errors"],
                     r["wer"], fmt((w - base[d]) * 100, 4), low, high, fmt(w / base[d] - 1)])
    write("products/P-005/data.csv",
          ["recording", "speed", "n_ref_words", "n_hyp_words", "substitutions", "deletions", "insertions", "errors",
           "wer", "wer_diff_points", "wer_diff_points_low", "wer_diff_points_high", "wer_rel_increase"], rows)


def tempo_rounds(dataset):
    walls = {}
    for r in read(f"data/{dataset}/raw/runs.csv"):
        walls[(r["rep"], r["docket"], r["speed"], r["segments"])] = float(r["wall_s"])
    return walls, sorted({k[0] for k in walls}, key=int)


def p006():
    """prep_saved of parallel segments with whole rounds resampled, for D-005 and D-010."""
    rows = []
    for dataset in ("D-005", "D-010"):
        if not (ROOT / f"data/{dataset}/raw/runs.csv").exists():
            continue
        walls, rounds = tempo_rounds(dataset)
        configs = sorted({(k[2], k[3]) for k in walls}, key=lambda c: (float(c[0]), int(c[1])))

        def saved(median, s, seg):
            return 1 - sum(median(d, s, seg) for d in RECORDINGS) / sum(median(d, s, "1") for d in RECORDINGS)

        stats = {c: (lambda median, c=c: saved(median, *c)) for c in configs if c[1] != "1"}
        ci = round_bootstrap(walls, rounds, stats)
        point = {}

        def median_all(*key):
            return statistics.median(walls[(r,) + key] for r in rounds)

        for c in configs:
            if c[1] == "1":
                continue
            point[c] = saved(median_all, *c)
            rows.append([dataset, c[0], c[1], len(rounds), fmt(point[c]), fmt(ci[c][0]), fmt(ci[c][1])])
    write("products/P-006/data.csv", ["dataset", "speed", "segments", "rounds", "prep_saved", "prep_saved_low", "prep_saved_high"], rows)


def p007():
    """Sequential and chunked decoding timed in the same jobs, with round intervals of time saved, and WER."""
    runs = read("data/D-008/raw/runs.csv")
    values = {(r["rep"], r["method"], r["speed"], r["docket"]): float(r["total_s"]) for r in runs}
    rounds = sorted({r["rep"] for r in runs}, key=int)
    configs = sorted({(r["method"], r["speed"]) for r in runs}, key=lambda c: (METHOD_ORDER.index(c[0]), float(c[1])))

    def total(median, m, s):
        return sum(median(m, s, d) for d in RECORDINGS)

    stats = {}
    for m, s in configs:
        stats[("own", m, s)] = lambda md, m=m, s=s: 1 - total(md, m, s) / total(md, m, "1.0")
        stats[("seq", m, s)] = lambda md, m=m, s=s: 1 - total(md, m, s) / total(md, "seq", "1.0")
    ci = round_bootstrap(values, rounds, stats)
    tim = {(r["method"], r["speed"]): r for r in read("data/D-008/derived/time_by_config.csv")}
    pooled = {}
    for r in read("data/D-008/derived/wer_by_run.csv"):
        if r["rep"] == "1":
            p = pooled.setdefault((r["method"], r["speed"]), [0, 0, 0, 0, 0, 0])
            for i, f in enumerate(("n_ref_words", "substitutions", "deletions", "insertions", "repeated_insertions", "n_hyp_words")):
                p[i] += int(r[f])
    stable = all(r["same_as_round1"] == "1" for r in read("data/D-008/derived/wer_by_run.csv"))
    rows = []
    for m in METHOD_ORDER:
        blocks = [r for r in read("data/D-008/derived/wer_blocks.csv") if r["method"] == m]
        if not blocks:
            continue
        header = ["docket", "speed", "block", "n_ref_words", "substitutions", "deletions", "insertions", "errors"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wer_blocks.csv"  # absolute, so ROOT / path is path itself
            write(path, header, [[r[k] for k in header] for r in blocks])
            wci = wer_intervals(path, "speed", "1.0")
        for s in sorted({c[1] for c in configs if c[0] == m}, key=float):
            n, sub, dele, ins, rep, nh = pooled[(m, s)]
            n1, s1, d1, i1, _, _ = pooled[(m, "1.0")]
            wer, wer1 = (sub + dele + ins) / n, (s1 + d1 + i1) / n1
            t = tim[(m, s)]
            rows.append([METHOD_LABEL[m], s, len(rounds), t["prep_s"], t["asr_s"], t["total_s"],
                         t["time_saved"], fmt(ci[("own", m, s)][0]), fmt(ci[("own", m, s)][1]),
                         t["time_saved_vs_seq"], fmt(ci[("seq", m, s)][0]), fmt(ci[("seq", m, s)][1]),
                         fmt(wer), fmt(wci[s]["wer"][0]), fmt(wci[s]["wer"][1]), fmt(wer / wer1 - 1),
                         fmt(wci[s]["rel"][0]), fmt(wci[s]["rel"][1]), fmt((wer - wer1) * 100, 4),
                         ins, rep, nh])
    write("products/P-007/data.csv",
          ["method", "speed", "rounds", "prep_s", "asr_s", "total_s", "time_saved", "time_saved_low", "time_saved_high",
           "time_saved_vs_seq", "time_saved_vs_seq_low", "time_saved_vs_seq_high", "wer", "wer_low", "wer_high",
           "wer_rel_increase", "wer_rel_increase_low", "wer_rel_increase_high", "wer_diff_points", "insertions",
           "repeated_insertions", "n_hyp_words"], rows)
    print(f"p007: hypotheses identical across rounds: {stable}")


def p008():
    """Where recognition time goes: encoder and decoder time, decoder calls and generated rows, by speed."""
    rows = []
    for r in read("data/D-008/derived/components_by_config.csv"):
        a = float(r["asr_s"])
        rows.append([METHOD_LABEL[r["method"]], r["speed"], r["comp_duration_s"], r["asr_s"], r["encoder_s"], r["decoder_s"],
                     r["other_s"], fmt(float(r["encoder_s"]) / a, 4), fmt(float(r["decoder_s"]) / a, 4),
                     r["encoder_calls"], r["decoder_calls"], r["decoder_rows"], r["n_hyp_words"]])
    write("products/P-008/data.csv",
          ["method", "speed", "comp_duration_s", "asr_s", "encoder_s", "decoder_s", "other_s", "encoder_share",
           "decoder_share", "encoder_calls", "decoder_calls", "decoder_rows", "n_hyp_words"], rows)


def p009():
    """Sequential decoding with small start offsets and with temperature fallback, against the default (D-002)."""
    rows = []
    for r in read("data/D-002/derived/wer_by_speed.csv"):
        rows.append(["default", "default", r["speed"], "0", r["n_ref_words"], r["substitutions"], r["deletions"], r["insertions"], r["errors"], r["wer"]])
    for r in read("data/D-009/derived/wer_by_setting.csv"):
        setting = f"offset {r['offset_ms']} ms" if r["variant"] == "offsets" else "temperature fallback"
        rows.append([setting, r["variant"], r["speed"], r["offset_ms"], r["n_ref_words"], r["substitutions"], r["deletions"], r["insertions"], r["errors"], r["wer"]])
    offsets = {}
    for r in rows:
        if r[1] == "offsets":
            offsets.setdefault(r[2], []).append(float(r[9]))
    out = []
    for r in rows:
        spread = offsets.get(r[2]) if r[1] == "offsets" else None
        rng = fmt((max(spread) - min(spread)) * 100, 4) if spread else ""
        out.append(r + [rng])
    write("products/P-009/data.csv",
          ["setting", "variant", "speed", "offset_ms", "n_ref_words", "substitutions", "deletions", "insertions", "errors", "wer",
           "offset_range_points"], out)


def p010():
    """Inserted words that repeat nearby recognized text: sequential (D-001) and chunked (D-007) decoding."""
    import jiwer
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    from repeats import insertion_spans

    d001 = ROOT / "data/D-001/raw"
    norm = EnglishTextNormalizer(json.loads((d001 / "model" / "normalizer.json").read_text()))
    refs = {d: norm((d001 / "ref" / f"{d}.txt").read_text(encoding="utf-8")) for d in RECORDINGS}
    rows = []
    for dataset, label in (("D-001", "sequential"), ("D-007", "chunked b16")):
        speeds = sorted({r["speed"] for r in read(f"data/D-007/raw/runs.csv")}, key=float)
        for s in speeds:
            c = [0] * 5
            for d in RECORDINGS:
                text = (ROOT / f"data/{dataset}/raw/hyp/{d}_{s}.txt").read_text(encoding="utf-8")
                o = jiwer.process_words(refs[d], norm(text))
                rep = sum(b - a for a, b, r in insertion_spans(o) if r)
                for i, v in enumerate((o.hits + o.substitutions + o.deletions, o.substitutions, o.deletions, o.insertions, rep)):
                    c[i] += v
            n, sub, dele, ins, rep = c
            rows.append([label, s, n, sub, dele, ins, rep, ins - rep, fmt((sub + dele + ins) / n), fmt((sub + dele + ins - rep) / n)])
    write("products/P-010/data.csv",
          ["decoding", "speed", "n_ref_words", "substitutions", "deletions", "insertions", "repeated_insertions",
           "other_insertions", "wer", "wer_without_repeats"], rows)


def p011():
    """Inserted words of the round-1 runs of D-008 by distance to the nominal join points of chunked decoding."""
    agg = {}
    for r in read("data/D-008/derived/insertions_by_join.csv"):
        a = agg.setdefault((r["method"], r["speed"], r["distance_from_s"], r["distance_to_s"], r["time_share"]), [0, 0])
        a[0] += int(r["inserted_words"])
        a[1] += int(r["repeated_inserted_words"])
    totals = {}
    for (m, s, *_), (n, rep) in agg.items():
        t = totals.setdefault((m, s), [0, 0])
        t[0] += n
        t[1] += rep
    rows = []
    for k in sorted(agg, key=lambda k: (METHOD_ORDER.index(k[0]), float(k[1]), float(k[2]))):
        m, s, lo, hi, share = k
        n, rep = agg[k]
        tn, trep = totals[(m, s)]
        rows.append([METHOD_LABEL[m], s, f"{lo}-{hi} s", share, n, fmt(n / tn, 4) if tn else "", rep, fmt(rep / trep, 4) if trep else ""])
    write("products/P-011/data.csv",
          ["method", "speed", "distance_band", "time_share", "inserted_words", "inserted_share", "repeated_inserted_words",
           "repeated_share"], rows)


if __name__ == "__main__":
    wanted = set(sys.argv[1:])
    for fn, needs in ((p005, "data/D-002/derived/wer_by_recording.csv"), (p006, "data/D-005/raw/runs.csv"),
                      (p007, "data/D-008/derived/time_by_config.csv"), (p008, "data/D-008/derived/components_by_config.csv"),
                      (p009, "data/D-009/derived/wer_by_setting.csv"), (p010, "data/D-007/raw/runs.csv"),
                      (p011, "data/D-008/derived/insertions_by_join.csv")):
        name = fn.__name__.replace("p0", "P-0")
        if wanted and name not in wanted:
            continue
        if (ROOT / needs).exists():
            fn()
            print(f"{name}: written")
        else:
            print(f"{name}: skipped, {needs} missing")
