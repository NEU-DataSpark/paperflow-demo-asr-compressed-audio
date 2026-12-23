#!/usr/bin/env python3
"""Build the context products P-005 to P-015 from the derived dataset tables.

Run from the study root (jiwer and the normalizer are needed for P-010 only):

    uv run --no-project --with transformers==5.19.0 --with jiwer==4.0.0 python tools/revision_products.py

It writes products/P-0JJ/data.csv; a product whose input tables do not exist yet is skipped. The envelopes are
written by hand and sealed with `paperflow seal P-0JJ`. These products answer no question and test no hypothesis:
they were added after the verdicts and are exploratory.

WER intervals follow rules/bootstrap-interval.yaml (tools/build_products.py, wer_intervals). Timing intervals over
repeated rounds follow rules/round-bootstrap.yaml: whole rounds are resampled, and every configuration of a
resample uses the same drawn rounds.
"""
import collections
import json
import random
import re
import statistics
import sys
import tempfile
from pathlib import Path

from build_products import ROOT, bounds, fmt, read, rule_params, wer_intervals, write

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


def tempo_rounds(path):
    walls = {}
    for r in read(path):
        walls[(r["rep"], r["docket"], r["speed"], r["segments"])] = float(r["wall_s"])
    return walls, sorted({k[0] for k in walls}, key=int)


def p006():
    """prep_saved of parallel segments with whole rounds resampled, for D-005, D-010 and each node of D-013.

    node_load1_median is the node's median 1-minute load average during the job, recorded for D-013 only.
    """
    rows = []
    jobs = [("D-005", "data/D-005/raw/runs.csv", "d0142"), ("D-010", "data/D-010/raw/runs.csv", "d0146")]
    jobs += [(f"D-013 {p.parent.name}", f"data/D-013/raw/{p.parent.name}/runs.csv", p.parent.name)
             for p in sorted((ROOT / "data/D-013/raw").glob("*/runs.csv"))]
    load = {}
    if (ROOT / "data/D-013/derived/load_by_node.csv").exists():
        load = {r["node"]: r["load1_median"] for r in read("data/D-013/derived/load_by_node.csv")}
    for dataset, path, node in jobs:
        if not (ROOT / path).exists():
            continue
        walls, rounds = tempo_rounds(path)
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
            single = sum(median_all(d, c[0], "1") for d in RECORDINGS)
            split = sum(median_all(d, c[0], c[1]) for d in RECORDINGS)
            rows.append([dataset, c[0], c[1], node, load.get(node, "") if dataset.startswith("D-013") else "", len(rounds),
                         fmt(single, 3), fmt(split, 3), fmt(point[c]), fmt(ci[c][0]), fmt(ci[c][1])])
    write("products/P-006/data.csv", ["dataset", "speed", "segments", "node", "node_load1_median", "rounds",
                                      "single_wall_s", "split_wall_s", "prep_saved", "prep_saved_low", "prep_saved_high"],
          rows)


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
    offsets, wer = {}, {}
    for r in rows:
        if r[1] == "offsets":
            offsets.setdefault(r[2], []).append(float(r[9]))
            wer[(r[2], r[3])] = float(r[9])
    out = []
    for r in rows:
        spread = offsets.get(r[2]) if r[1] == "offsets" else None
        rng = fmt((max(spread) - min(spread)) * 100, 4) if spread else ""
        if r[1] == "offsets":
            # Change against offset 0 at the same factor, and the H-001 statistic (relative WER increase over 1.0x)
            # computed with the same offset at both factors.
            rel0 = fmt(float(r[9]) / wer[(r[2], "0")] - 1)
            paired = fmt(float(r[9]) / wer[("1.0", r[3])] - 1) if r[2] != "1.0" else ""
        else:
            rel0 = paired = ""
        out.append(r + [rng, rel0, paired])
    write("products/P-009/data.csv",
          ["setting", "variant", "speed", "offset_ms", "n_ref_words", "substitutions", "deletions", "insertions", "errors", "wer",
           "offset_range_points", "wer_rel_vs_offset0", "wer_rel_increase_same_offset"], out)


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

BLOCK_SIZES = [200, 400, 800, 1600]
SENSITIVITY = [  # dataset, hypothesis, condition column, base condition, statistic, threshold
    ("D-002", "H-001", "speed", "1.0", "rel", 0.10),
    ("D-006", "H-002", "segments", "1", "diff", 0.5),
    ("D-007", "H-003", "speed", "1.0", "rel", 0.10),
]


def merged_intervals(path, by, base, merge):
    """wer_intervals of tools/build_products.py with every `merge` consecutive 200-word blocks of a recording joined
    into one block; merge 1 gives the same draws, and so the same bounds, as wer_intervals."""
    prm = rule_params()
    n, err = {}, {}
    for r in read(path):
        key = (r["docket"], int(r["block"]) // merge)
        n[(r[by],) + key] = n.get((r[by],) + key, 0) + int(r["n_ref_words"])
        err[(r[by],) + key] = err.get((r[by],) + key, 0) + int(r["errors"])
    conds = sorted({k[0] for k in n}, key=float)
    words = {k[1:]: v for k, v in n.items() if k[0] == base}
    recs = sorted({k[0] for k in words})
    blocks = {d: sorted(b for (dd, b) in words if dd == d) for d in recs}
    rng = random.Random(prm["seed"])
    draws = {c: {"rel": [], "diff": []} for c in conds}
    for _ in range(prm["resamples"]):
        picked = [(d, b) for d in recs for b in rng.choices(blocks[d], k=len(blocks[d]))]
        total = sum(words[k] for k in picked)
        w = {c: sum(err[(c,) + k] for k in picked) / total for c in conds}
        for c in conds:
            draws[c]["rel"].append(w[c] / w[base] - 1)
            draws[c]["diff"].append((w[c] - w[base]) * 100)
    point = {c: sum(err[(c,) + k] for k in words) / sum(words.values()) for c in conds}
    est = {c: {"rel": point[c] / point[base] - 1, "diff": (point[c] - point[base]) * 100} for c in conds}
    return {c: {k: (est[c][k], *bounds(v, prm["level"])) for k, v in draws[c].items()} for c in conds}, \
        sum(len(b) for b in blocks.values())


def reading(stat, threshold, low, high):
    if stat == "rel":
        return "above" if low > threshold else "at or below" if high <= threshold else "crosses"
    if -threshold <= low and high <= threshold:
        return "within"
    return "beyond" if low > threshold or high < -threshold else "crosses"


def p012():
    """Bootstrap intervals of the tested WER statistics with longer blocks (200-word blocks joined 2, 4 or 8 at a time)."""
    rows = []
    for dataset, hyp, by, base, stat, threshold in SENSITIVITY:
        for size in BLOCK_SIZES:
            ci, n_blocks = merged_intervals(f"data/{dataset}/derived/wer_blocks.csv", by, base, size // 200)
            for c in sorted(ci, key=float):
                if c == base:
                    continue
                est, low, high = ci[c][stat]
                digits = 6 if stat == "rel" else 4
                rows.append([dataset, hyp, by, c, size, n_blocks, stat, fmt(est, digits), fmt(low, digits),
                             fmt(high, digits), reading(stat, threshold, low, high)])
    write("products/P-012/data.csv",
          ["dataset", "hypothesis", "condition", "value", "block_words", "blocks", "statistic", "estimate", "low",
           "high", "reading"], rows)


def p013():
    """The D-008 profiler against unprofiled runs: wall time and shares with and without CUDA synchronization."""
    by = {(r["method"], r["speed"], r["pass"]): r for r in read("data/D-011/derived/trace_by_config.csv")}
    same = {}
    for r in read("data/D-011/derived/hyp_identity.csv"):
        key = (r["method"], r["speed"])
        same[key] = same.get(key, True) and r["same_as_plain_pass"] == "yes" and r["same_as_d008_round1"] == "yes"
    rows = []
    for m in ("sequential", "chunked b16"):
        for s in sorted({k[1] for k in by if k[0] == m}, key=float):
            plain, ev, sy = (by[(m, s, p)] for p in ("plain", "events", "sync"))
            pa = float(plain["asr_s"])
            rows.append([m, s, plain["chunks"], fmt(pa, 3), ev["asr_s"], sy["asr_s"], fmt(float(ev["asr_s"]) / pa - 1, 4),
                         fmt(float(sy["asr_s"]) / pa - 1, 4), ev["encoder_s"], sy["encoder_s"], ev["decoder_s"],
                         sy["decoder_s"], ev["encoder_share"], sy["encoder_share"], ev["decoder_share"],
                         sy["decoder_share"], ev["encoder_calls"], ev["decoder_calls"], "yes" if same[(m, s)] else "no"])
    write("products/P-013/data.csv",
          ["method", "speed", "chunks", "asr_s_plain", "asr_s_events", "asr_s_sync", "events_slowdown", "sync_slowdown",
           "encoder_s_events", "encoder_s_sync", "decoder_s_events", "decoder_s_sync", "encoder_share_events",
           "encoder_share_sync", "decoder_share_events", "decoder_share_sync", "encoder_calls", "decoder_calls",
           "same_text"], rows)


def p014():
    """Rows each encoder call received: how often each 30 s window or chunk is encoded."""
    rows = []
    table = read("data/D-014/derived/encoder_calls_by_config.csv")
    one = {}
    for r in table:
        if r["speed"] == "1.0":
            chunked = r["chunks"] != r["recordings"]
            extra = int(r["encoder_rows"]) - (int(r["chunks"]) if chunked else float(r["audio_30s_windows"]))
            one[r["method"]] = (float(r["asr_s"]), float(r["asr_s"]) - extra * float(r["ms_per_row"]) / 1000)
    for r in table:
        rows_n, windows = int(r["encoder_rows"]), float(r["audio_30s_windows"])
        chunked = r["chunks"] != r["recordings"]
        units = int(r["chunks"]) if chunked else windows
        extra = rows_n - units
        extra_s = extra * float(r["ms_per_row"]) / 1000
        rows.append([r["method"], r["speed"], r["chunks"] if chunked else "", r["batches_of_16"], fmt(windows, 1),
                     r["encoder_calls"], r["encoder_rows"], r["calls_with_16_rows"], r["max_frames"],
                     fmt(rows_n / windows, 3), r["rows_per_chunk"], r["encoder_s"], r["ms_per_row"], fmt(extra_s, 3),
                     r["asr_s"], fmt(extra_s / float(r["asr_s"]), 4), fmt(float(r["asr_s"]) - extra_s, 3),
                     fmt(1 - float(r["asr_s"]) / one[r["method"]][0], 4),
                     fmt(1 - (float(r["asr_s"]) - extra_s) / one[r["method"]][1], 4)])
    write("products/P-014/data.csv",
          ["method", "speed", "chunks", "batches_of_16", "audio_30s_windows", "encoder_calls", "encoder_rows",
           "calls_with_16_rows", "max_frames", "rows_per_window", "rows_per_chunk", "encoder_s", "ms_per_row",
           "repeat_encoder_s", "asr_s", "repeat_share", "asr_s_without_repeat", "asr_saved",
           "asr_saved_without_repeat"], rows)


def p015():
    """Sequential decoding with and without temperature fallback, timed in one job: how often the fallback fires."""
    table = read("data/D-012/derived/fallback_by_config.csv")
    ident = collections.Counter((r["variant"], r["speed"]) for r in read("data/D-012/derived/hyp_identity.csv")
                                if r["same_as_earlier_run"] == "yes")
    by = {(r["variant"], r["speed"]): r for r in table}
    rows = []
    for r in table:
        d = by[("default", r["speed"])]
        one = by[(r["variant"], "1.0")]
        windows, decodes = int(r["windows"]), int(r["decodes"])
        rows.append([r["variant"], r["speed"], r["recordings"], windows, r["windows_failed_at_0"],
                     fmt(int(r["windows_failed_at_0"]) / windows, 4), decodes, decodes - windows,
                     r["final_temp_above_0"], r["failed_ratio"], r["failed_logprob"], r["failed_both"],
                     r["still_failing_at_1.0"], r["asr_s"], d["asr_s"], fmt(float(r["asr_s"]) / float(d["asr_s"]) - 1, 4),
                     fmt(1 - float(r["asr_s"]) / float(one["asr_s"]), 4), r["n_ref_words"], r["errors"], r["wer"],
                     d["wer"], ident[(r["variant"], r["speed"])]])
    write("products/P-015/data.csv",
          ["variant", "speed", "recordings", "windows", "windows_failed_at_0", "failed_share", "decodes",
           "extra_decodes", "final_temp_above_0", "failed_ratio", "failed_logprob", "failed_both",
           "still_failing_at_1.0", "asr_s", "asr_s_default", "fallback_time_cost", "time_saved", "n_ref_words",
           "errors", "wer", "wer_default", "same_text_as_earlier"], rows)


if __name__ == "__main__":
    wanted = set(sys.argv[1:])
    for fn, needs in ((p005, "data/D-002/derived/wer_by_recording.csv"), (p006, "data/D-005/raw/runs.csv"),
                      (p007, "data/D-008/derived/time_by_config.csv"), (p008, "data/D-008/derived/components_by_config.csv"),
                      (p009, "data/D-009/derived/wer_by_setting.csv"), (p010, "data/D-007/raw/runs.csv"),
                      (p011, "data/D-008/derived/insertions_by_join.csv"), (p012, "data/D-002/derived/wer_blocks.csv"),
                      (p013, "data/D-011/derived/trace_by_config.csv"), (p014, "data/D-014/derived/encoder_calls_by_config.csv"),
                      (p015, "data/D-012/derived/fallback_by_config.csv")):
        name = fn.__name__.replace("p0", "P-0")
        if wanted and name not in wanted:
            continue
        if (ROOT / needs).exists():
            fn()
            print(f"{name}: written")
        else:
            print(f"{name}: skipped, {needs} missing")
