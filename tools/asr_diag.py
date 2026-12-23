#!/usr/bin/env python3
"""Diagnostic recognition runs for the v4 revision of the time-compression paper (D-011, D-012).

Runs inside one Slurm GPU job each (tools/hpc/asr_diag.sbatch), on the same model, software and GPU type as D-008
and D-009. It imports the helpers of asr_revision.py and run_asr.py (same directory, unchanged), so the audio
preparation, the decoding settings and the D-008 profiler are the same code.

--mode trace     (D-011) why the chunked method calls the encoder more often than it has batches, and how much the
                 per-call CUDA synchronization of the D-008 profiler changes the encoder and decoder shares. Every
                 setting (3 recordings x 4 speed factors x sequential "seq" and chunked batch-16 "b16") is
                 transcribed in three passes, in one order shuffled with seed 20261223:
                   plain   no hooks: the wall time of the run (asr_s), as in D-008.
                   events  forward hooks that only record CUDA events (no synchronization) at the start and end of
                           every encoder call and every decoder step, read after the run. They also count the
                           audio chunks the pipeline cut (feature extractor calls), the encoder calls, the rows
                           (audio windows) each encoder call received, and where each encoder call came from (the
                           chain of transformers functions on the Python stack).
                   sync    the D-008 profiler (CUDA synchronized at every hook), unchanged.
--mode fallback  (D-012) sequential decoding with Whisper's temperature fallback, exactly as the fallback variant of
                 D-009 (temperatures 0.0 to 1.0 in steps of 0.2, compression_ratio_threshold 1.35,
                 logprob_threshold -1.0) at 1.0x, 1.5x, 2.0x and 3.0x, counting how many 30 s windows were decoded,
                 how many failed a threshold and were decoded again, at which temperature, and which threshold
                 they failed. Each setting is also decoded once without the fallback (greedy, as D-008), in one order
                 shuffled with seed 20261223, so the time the fallback costs is measured in the same job.

--mode encrows   (D-014) the events pass of --mode trace only, for sequential and chunked batch-16 decoding at 1.0x
                 and 2.0x, recording every encoder call: the rows (audio windows) it received, their length in
                 feature frames, and its CUDA-event time. In D-011 the row count was read from the hook's positional
                 arguments and came out as 0, because the model passes input_features as a keyword; the hook now
                 reads the keyword.

Outputs (written as each run finishes; a rerun skips finished runs):
  trace:    <out>/trace.csv, <out>/callers.csv, <out>/hyp/<run id>.txt, <out>/env-<job id>.json
  encrows:  <out>/trace.csv, <out>/enc_calls.csv, <out>/hyp/<run id>.txt, <out>/env-<job id>.json
  fallback: <out>/fallback.csv, <out>/windows.csv, <out>/hyp/<run id>.txt, <out>/env-<job id>.json

Usage:
  python asr_diag.py --mode trace|encrows|fallback --audio-dir DIR --tmp-dir DIR --out-dir DIR --model-dir SNAP [--revision SHA]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import platform
import random
import socket
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_revision import FALLBACK, Profiler, call_kwargs, software
from run_asr import RECORDINGS, SR, cpu_info, duration, gpu_info, now, run, scheduler, sha256, tempo_filter

TRACE_SPEEDS = ["1.0", "1.25", "1.5", "2.0"]
TRACE_METHODS = ["seq", "b16"]
PASSES = ["plain", "events", "sync"]
FALLBACK_SPEEDS = ["1.0", "1.5", "2.0", "3.0"]
SEED = 20261223

TRACE_FIELDS = ["run_order", "run_id", "pass", "method", "docket", "speed", "comp_duration_s", "chunks",
                "asr_s", "encoder_calls", "encoder_rows", "encoder_s", "decoder_calls", "decoder_rows", "decoder_s",
                "other_s", "n_hyp_words", "started_utc", "finished_utc"]
CALLER_FIELDS = ["run_id", "caller", "calls", "rows"]
ENC_CALL_FIELDS = ["run_id", "call", "rows", "frames", "encoder_ms"]
ENCROWS_SPEEDS = ["1.0", "2.0"]
FALLBACK_FIELDS = ["run_order", "run_id", "variant", "docket", "speed", "comp_duration_s", "asr_s", "windows",
                   "windows_failed_at_0", "decodes", "final_temp_0", "final_temp_above_0", "failed_ratio",
                   "failed_logprob", "failed_both", "still_failing_at_1.0", "n_hyp_words", "started_utc",
                   "finished_utc"]
WINDOW_FIELDS = ["run_id", "decode", "window", "temperature", "needs_fallback", "compression_ratio", "avg_logprob",
                 "ratio_failed", "logprob_failed", "n_tokens"]


def caller_chain(stack: list) -> str:
    """The transformers functions on the stack above the encoder call, outermost first (pipeline to encoder)."""
    names = []
    for fr in stack:
        if "/transformers/" in fr.filename and fr.name not in {"_call_impl", "_wrapped_call_impl", "__call__",
                                                                "decorate_context", "wrapper", "forward"}:
            names.append(fr.name)
    return ">".join(names[-6:])


class EventTracer:
    """CUDA events at every encoder call and every decoder step, no synchronization; counts and callers."""

    def __init__(self, model, torch) -> None:
        self.torch, self.on = torch, False
        self.reset()
        enc = model.get_encoder()
        self.handles = [enc.register_forward_pre_hook(self._enc_pre, with_kwargs=True),
                        enc.register_forward_hook(self._enc_post),
                        model.register_forward_pre_hook(self._top_pre, with_kwargs=True),
                        model.register_forward_hook(self._top_post)]

    def reset(self) -> None:
        self.enc, self.top = [], []  # (start event, end event)
        self.enc_calls = self.enc_rows = self.top_calls = self.rows = 0
        self.callers = collections.Counter()
        self.caller_rows = collections.Counter()
        self.call_shapes = []  # (rows, frames) of every encoder call
        self._enc_ev = self._top_ev = None
        self._in_top = False
        self.enc_in_top = []

    def _event(self):
        ev = self.torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def _enc_pre(self, mod, args, kwargs):
        if self.on:
            x = kwargs.get("input_features", args[0] if args else None)
            n = int(x.shape[0]) if x is not None else 0
            self.call_shapes.append((n, int(x.shape[-1]) if x is not None else 0))
            c = caller_chain(traceback.extract_stack()[:-1])
            self.callers[c] += 1
            self.caller_rows[c] += n
            self.enc_rows += n
            self._enc_ev = self._event()

    def _enc_post(self, mod, args, out):
        if self.on and self._enc_ev is not None:
            pair = (self._enc_ev, self._event())
            self.enc.append(pair)
            if self._in_top:
                self.enc_in_top.append(pair)
            self.enc_calls += 1
            self._enc_ev = None

    def _top_pre(self, mod, args, kwargs):
        if self.on:
            ids = kwargs.get("decoder_input_ids")
            if ids is None and len(args) > 1:
                ids = args[1]
            self.rows += int(ids.shape[0]) if ids is not None else 0
            self._in_top = True
            self._top_ev = self._event()

    def _top_post(self, mod, args, out):
        if self.on and self._top_ev is not None:
            self.top.append((self._top_ev, self._event()))
            self.top_calls += 1
            self._in_top = False
            self._top_ev = None

    def seconds(self) -> tuple[float, float]:
        """Encoder seconds and decoder seconds (decoder steps minus encoder calls made inside them)."""
        self.torch.cuda.synchronize()
        span = lambda pairs: sum(a.elapsed_time(b) for a, b in pairs) / 1000.0
        enc = span(self.enc)
        self.call_ms = [a.elapsed_time(b) for a, b in self.enc]
        return enc, span(self.top) - span(self.enc_in_top)


class FallbackCounter:
    """Wraps the model's _need_fallback to record every decode of a window, its outcome and which threshold failed.

    ratio_failed and logprob_failed compare with the fallback thresholds (asr_revision.FALLBACK) in both variants, so the
    greedy runs show which windows would have been decoded again. In the greedy runs the model's own thresholds are
    None, and avg_logprob is NaN when the scores are not returned (logprob_failed is then False).
    """

    def __init__(self, model) -> None:
        self.model, self.orig = model, model._need_fallback
        model._need_fallback = self._wrapped
        self.reset()

    def reset(self) -> None:
        self.records = []

    def _wrapped(self, seek_sequence, seek_outputs, index, logits_processor, generation_config, vocab_size,
                 temperature):
        needs, skip = self.orig(seek_sequence, seek_outputs, index, logits_processor, generation_config, vocab_size,
                                temperature)
        ratio = float(self.model._retrieve_compression_ratio(seek_sequence, vocab_size))
        try:
            lp = float(self.model._retrieve_avg_logprobs(seek_outputs[index]["scores"], seek_sequence, temperature))
        except Exception:  # noqa: BLE001 - the record keeps what it can; the decision above is the model's own
            lp = float("nan")
        self.records.append({"temperature": float(temperature or 0.0), "needs_fallback": bool(needs),
                             "compression_ratio": round(ratio, 4), "avg_logprob": round(lp, 4),
                             "ratio_failed": ratio > FALLBACK["compression_ratio_threshold"],
                             "logprob_failed": lp < FALLBACK["logprob_threshold"],
                             "n_tokens": len(seek_sequence)})
        return needs, skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["trace", "encrows", "fallback"], required=True)
    ap.add_argument("--audio-dir", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--revision", default="")
    ap.add_argument("--recordings", default=",".join(RECORDINGS))
    args = ap.parse_args()
    recordings = args.recordings.split(",")
    (args.out_dir / "hyp").mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "trace":
        work = [(f"{p}_{m}_{d}_{s}", p, m, d, s) for d in recordings for s in TRACE_SPEEDS for m in TRACE_METHODS
                for p in PASSES]
        random.Random(SEED).shuffle(work)
    elif args.mode == "encrows":
        work = [(f"events_{m}_{d}_{s}", "events", m, d, s) for d in recordings for s in ENCROWS_SPEEDS
                for m in TRACE_METHODS]
        random.Random(SEED).shuffle(work)
    else:
        work = [(f"{'fbc' if v == 'fallback' else 'def'}_{d}_{s}", v, "seq", d, s) for d in recordings
                for s in FALLBACK_SPEEDS for v in ("fallback", "default")]
        random.Random(SEED).shuffle(work)

    audio = {d: {"file": f"{d}.mp3", "sha256": sha256(args.audio_dir / f"{d}.mp3"),
                 "duration_s": duration(args.audio_dir / f"{d}.mp3")} for d in recordings}
    env = {"started_utc": now(), "mode": args.mode, "order": [w[0] for w in work], "host": socket.gethostname(),
           "os": platform.platform(), "scheduler": scheduler(), "cpu": cpu_info(), "gpu": gpu_info()}
    env["software"] = software(args.model_dir, args.revision) | {
        "script_sha256": sha256(Path(__file__)),
        "helpers_asr_revision_sha256": sha256(Path(__file__).resolve().parent / "asr_revision.py")}
    env["audio"] = audio
    env_path = args.out_dir / f"env-{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    env_path.write_text(json.dumps(env, indent=2) + "\n")

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import pipeline

    t0 = time.perf_counter()
    asr = pipeline("automatic-speech-recognition", model=str(args.model_dir), dtype=torch.float16, device="cuda:0")
    load_model_s = time.perf_counter() - t0

    def prepare(d: str, speed: str, wav: Path) -> None:
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(args.audio_dir / f"{d}.mp3")]
        filt = tempo_filter(speed)
        if filt:
            cmd += ["-filter:a", filt]
        cmd += ["-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(wav)]
        run(cmd)

    # Count the chunks the pipeline cuts: one feature extractor call per chunk (one per run for sequential).
    fe_calls = [0]
    fe = asr.feature_extractor
    orig_fe_call = fe.__class__.__call__

    def counting_call(self, *a, **k):
        fe_calls[0] += 1
        return orig_fe_call(self, *a, **k)

    fe.__class__.__call__ = counting_call

    traced = args.mode in ("trace", "encrows")
    variant = "fallback" if args.mode == "fallback" else "default"
    methods = sorted({w[2] for w in work})
    t0 = time.perf_counter()
    clip = args.tmp_dir / "warmup.wav"
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-t", "60", "-i", str(args.audio_dir / f"{recordings[0]}.mp3"),
         "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(clip)])
    warm, _ = sf.read(clip, dtype="float32")
    clip.unlink()
    variants = [variant] if traced else ["fallback", "default"]
    for m in methods:
        for v in variants:
            asr({"raw": np.zeros(SR * 30, dtype=np.float32), "sampling_rate": SR}, **call_kwargs(m, v))
            asr({"raw": warm, "sampling_rate": SR}, **call_kwargs(m, v))
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t0

    main_path = args.out_dir / ("trace.csv" if traced else "fallback.csv")
    side_path = args.out_dir / {"trace": "callers.csv", "encrows": "enc_calls.csv", "fallback": "windows.csv"}[args.mode]
    fields = TRACE_FIELDS if traced else FALLBACK_FIELDS
    side_fields = {"trace": CALLER_FIELDS, "encrows": ENC_CALL_FIELDS, "fallback": WINDOW_FIELDS}[args.mode]
    done = set()
    if main_path.exists():
        with main_path.open(newline="") as fh:
            done = {r["run_id"] for r in csv.DictReader(fh)}
    else:
        with main_path.open("w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields, lineterminator="\n").writeheader()
        with side_path.open("w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=side_fields, lineterminator="\n").writeheader()
    env["runs_already_done"] = len(done)
    order = len(done)

    counter = FallbackCounter(asr.model) if args.mode == "fallback" else None

    for run_id, pss, method, d, speed in work:
        if run_id in done:
            continue
        order += 1
        started = now()
        wav = args.tmp_dir / f"{run_id}.wav"
        prepare(d, speed, wav)
        x, sr = sf.read(wav, dtype="float32")
        wav.unlink()
        assert sr == SR
        # Hooks are attached for their own pass only, so the plain pass runs the model as D-008 timed it.
        tracer = EventTracer(asr.model, torch) if pss == "events" else None
        prof = Profiler(asr.model, torch) if pss == "sync" else None
        for h in (tracer, prof):
            if h:
                h.on = True
        if counter:
            counter.reset()
        fe_calls[0] = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = asr({"raw": x, "sampling_rate": SR}, **call_kwargs(method, variant if traced else pss))
        torch.cuda.synchronize()
        asr_s = time.perf_counter() - t0
        text = res["text"].strip()
        (args.out_dir / "hyp" / f"{run_id}.txt").write_text(text + "\n", encoding="utf-8")
        base = {"run_order": order, "run_id": run_id, "docket": d, "speed": speed,
                "comp_duration_s": f"{len(x) / SR:.3f}", "asr_s": f"{asr_s:.3f}", "n_hyp_words": len(text.split()),
                "started_utc": started}
        side = []
        if traced:
            row = base | {"pass": pss, "method": method, "chunks": fe_calls[0]}
            if pss == "events":
                enc_s, dec_s = tracer.seconds()
                row |= {"encoder_calls": tracer.enc_calls, "encoder_rows": tracer.enc_rows,
                        "encoder_s": f"{enc_s:.3f}", "decoder_calls": tracer.top_calls,
                        "decoder_rows": tracer.rows, "decoder_s": f"{dec_s:.3f}",
                        "other_s": f"{asr_s - enc_s - dec_s:.3f}"}
                side = [{"run_id": run_id, "caller": c, "calls": n, "rows": tracer.caller_rows[c]}
                        for c, n in sorted(tracer.callers.items())]
                if args.mode == "encrows":
                    side = [{"run_id": run_id, "call": i + 1, "rows": r, "frames": f, "encoder_ms": f"{ms:.3f}"}
                            for i, ((r, f), ms) in enumerate(zip(tracer.call_shapes, tracer.call_ms, strict=True))]
            elif pss == "sync":
                dec_s = prof.top_s - prof.enc_in_top_s
                row |= {"encoder_calls": prof.enc_calls, "encoder_s": f"{prof.enc_s:.3f}",
                        "decoder_calls": prof.top_calls, "decoder_rows": prof.rows, "decoder_s": f"{dec_s:.3f}",
                        "other_s": f"{asr_s - prof.enc_s - dec_s:.3f}"}
            for h in (tracer, prof):
                if h:
                    h.on = False
                    for handle in h.handles:
                        handle.remove()
        else:
            # Sequential long-form decoding decodes one 30 s window at a time: first at temperature 0.0, then,
            # while it fails a threshold, again at 0.2, 0.4, ... 1.0. A window's last decode is the one it keeps.
            recs, window = counter.records, 0
            for r in recs:
                window += r["temperature"] == 0.0
                r["window"] = window
            last = {r["window"]: r for r in recs}
            failed = [r for r in recs if r["needs_fallback"]]
            row = base | {"variant": pss, "windows": window, "windows_failed_at_0": sum(1 for r in recs if r["temperature"] == 0.0
                                                                     and r["needs_fallback"]),
                          "decodes": len(recs),
                          "final_temp_0": sum(1 for r in last.values() if r["temperature"] == 0.0),
                          "final_temp_above_0": sum(1 for r in last.values() if r["temperature"] > 0.0),
                          "failed_ratio": sum(1 for r in failed if r["ratio_failed"] and not r["logprob_failed"]),
                          "failed_logprob": sum(1 for r in failed if r["logprob_failed"] and not r["ratio_failed"]),
                          "failed_both": sum(1 for r in failed if r["ratio_failed"] and r["logprob_failed"]),
                          "still_failing_at_1.0": sum(1 for r in last.values() if r["needs_fallback"])}
            side = [{"run_id": run_id, "decode": i + 1, **{k: r[k] for k in WINDOW_FIELDS if k in r}}
                    for i, r in enumerate(recs)]
        row["finished_utc"] = now()
        with main_path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields, lineterminator="\n").writerow(row)
        with side_path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=side_fields, lineterminator="\n").writerows(side)
        print(json.dumps(row), flush=True)

    env.update({"finished_utc": now(), "model_load_s": round(load_model_s, 3), "warmup_s": round(warmup_s, 3)})
    env_path.write_text(json.dumps(env, indent=2) + "\n")


if __name__ == "__main__":
    main()
