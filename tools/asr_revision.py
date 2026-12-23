#!/usr/bin/env python3
"""Recognition runs for the v3 revision of the time-compression paper (D-008, D-009) with whisper-large-v3-turbo.

Runs inside one Slurm GPU job each (tools/hpc/asr_revision.sbatch). It reuses the helpers of run_asr.py (same
directory, unchanged) so the audio preparation and the recorded environment are the same as in D-001 and D-007.

--mode repeat   (D-008) one repetition of sequential and chunked batched decoding in the same job, so both methods
                share one GPU, node, driver and software. Methods: seq (sequential long-form, as D-001), b16
                (chunked, chunk_length_s=30, batch_size=16, as D-007) and b64 (chunked, batch_size=64). Each of
                3 recordings x 4 speed factors x 3 methods is prepared with ffmpeg (prep_s), read (load_s) and
                transcribed (asr_s, CUDA synchronized), in an order shuffled with the repetition number as seed.
                With --profile, a second, separate pass transcribes every setting once more with forward hooks that
                time the encoder and the decoder steps (CUDA synchronized at every hook) and count decoder calls
                and generated token rows; its times are not the timed runs above.
--mode robust   (D-009) sequential long-form decoding only. --variant offsets: drop the first 0, 10, 20, 30 or
                40 ms of the time-compressed audio at 1.0x, 1.25x and 1.5x, to see how much WER moves with a
                change of the input that nobody would hear. --variant fallback: Whisper's temperature fallback on
                (temperatures 0.0 to 1.0 in steps of 0.2, compression_ratio_threshold 1.35, logprob_threshold -1.0)
                at 1.0x, 1.5x, 2.0x and 3.0x.

Outputs (written as each run finishes; a rerun skips finished runs):
  <out>/runs.csv, <out>/hyp/<run id>.txt, <out>/hyp/<run id>.json (timestamped segments), <out>/env-<job id>.json
  <out>/components.csv (repeat --profile only)

Usage:
  python asr_revision.py --mode repeat --rep N [--profile] --audio-dir DIR --tmp-dir DIR --out-dir DIR --model-dir SNAP
  python asr_revision.py --mode robust --variant offsets|fallback --audio-dir DIR --tmp-dir DIR --out-dir DIR --model-dir SNAP
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_asr import (GENERATE, RECORDINGS, SR, cpu_info, duration, gpu_info, now, run, scheduler,  # noqa: E402
                     sha256, tempo_filter)

CHUNK_LENGTH_S = 30
METHODS = {"seq": None, "b16": 16, "b64": 64}
REPEAT_SPEEDS = ["1.0", "1.25", "1.5", "2.0"]
OFFSET_SPEEDS = ["1.0", "1.25", "1.5"]
OFFSETS_MS = [0, 10, 20, 30, 40]
FALLBACK_SPEEDS = ["1.0", "1.5", "2.0", "3.0"]
FALLBACK = {"temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), "compression_ratio_threshold": 1.35,
            "logprob_threshold": -1.0}
FIELDS = ["run_order", "run_id", "rep", "method", "variant", "docket", "speed", "offset_ms", "orig_duration_s",
          "comp_duration_s", "prep_s", "load_s", "asr_s", "total_s", "n_hyp_words", "n_segments", "gpu_peak_mem_gb",
          "started_utc", "finished_utc"]
COMPONENT_FIELDS = ["run_id", "method", "docket", "speed", "comp_duration_s", "asr_s", "encoder_s", "encoder_calls",
                    "decoder_s", "decoder_calls", "decoder_rows", "other_s", "n_hyp_words"]


def generate_kwargs(variant: str) -> dict:
    if variant == "fallback":
        return {k: v for k, v in GENERATE.items() if k != "do_sample"} | FALLBACK
    return dict(GENERATE)


def call_kwargs(method: str, variant: str) -> dict:
    kw = {"generate_kwargs": generate_kwargs(variant), "return_timestamps": True}
    if METHODS[method] is not None:
        kw.update(chunk_length_s=CHUNK_LENGTH_S, batch_size=METHODS[method])
    return kw


def software(model_dir: Path, revision: str) -> dict:
    import importlib.metadata as md

    import torch
    pkgs = {p: md.version(p) for p in ["torch", "transformers", "numpy", "soundfile", "accelerate", "huggingface_hub",
                                       "tokenizers", "safetensors"]}
    weights = model_dir / "model.safetensors"
    return {"python": sys.version.split()[0], "executable": sys.executable, "packages": pkgs,
            "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "ffmpeg": run(["ffmpeg", "-version"]).splitlines()[0],
            "model": {"id": "openai/whisper-large-v3-turbo", "revision": revision, "snapshot_dir": str(model_dir),
                      "model_safetensors_sha256": sha256(weights) if weights.exists() else None},
            "script_sha256": sha256(Path(__file__)),
            "helpers_run_asr_sha256": sha256(Path(__file__).resolve().parent / "run_asr.py"),
            "generate_kwargs": GENERATE, "fallback_generate_kwargs": generate_kwargs("fallback"),
            "methods": {m: ("sequential (return_timestamps=True)" if b is None else
                            f"chunked batched, chunk_length_s={CHUNK_LENGTH_S}, batch_size={b}, return_timestamps=True")
                        for m, b in METHODS.items()},
            "dtype": "float16"}


class Profiler:
    """Times the encoder and the decoder steps of the model with forward hooks, CUDA synchronized at every hook."""

    def __init__(self, model, torch) -> None:
        self.torch, self.handles, self.on = torch, [], False
        self.reset()
        enc = model.get_encoder()
        self.handles += [enc.register_forward_pre_hook(self._enc_pre), enc.register_forward_hook(self._enc_post)]
        self.handles += [model.register_forward_pre_hook(self._top_pre, with_kwargs=True),
                         model.register_forward_hook(self._top_post)]

    def reset(self) -> None:
        self.enc_s = self.top_s = self.enc_in_top_s = 0.0
        self.enc_calls = self.top_calls = self.rows = 0
        self._enc_t0 = self._top_t0 = None
        self._in_top = False

    def _now(self) -> float:
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def _enc_pre(self, mod, args):
        if self.on:
            self._enc_t0 = self._now()

    def _enc_post(self, mod, args, out):
        if self.on and self._enc_t0 is not None:
            dt = self._now() - self._enc_t0
            self.enc_s += dt
            self.enc_calls += 1
            if self._in_top:
                self.enc_in_top_s += dt
            self._enc_t0 = None

    def _top_pre(self, mod, args, kwargs):
        if self.on:
            ids = kwargs.get("decoder_input_ids")
            if ids is None and len(args) > 1:
                ids = args[1]
            self.rows += int(ids.shape[0]) if ids is not None else 0
            self._in_top = True
            self._top_t0 = self._now()

    def _top_post(self, mod, args, out):
        if self.on and self._top_t0 is not None:
            self.top_s += self._now() - self._top_t0
            self.top_calls += 1
            self._in_top = False
            self._top_t0 = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["repeat", "robust"], required=True)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--variant", choices=["offsets", "fallback"])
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

    # Work list: (run id, rep, method, variant, docket, speed, offset ms)
    work = []
    if args.mode == "repeat":
        for d in recordings:
            for s in REPEAT_SPEEDS:
                for m in METHODS:
                    work.append((f"r{args.rep}_{m}_{d}_{s}", args.rep, m, "default", d, s, 0))
        random.Random(args.rep).shuffle(work)
    elif args.variant == "offsets":
        for d in recordings:
            for s in OFFSET_SPEEDS:
                for o in OFFSETS_MS:
                    work.append((f"off{o}_{d}_{s}", 1, "seq", "offsets", d, s, o))
    elif args.variant == "fallback":
        for d in recordings:
            for s in FALLBACK_SPEEDS:
                work.append((f"fb_{d}_{s}", 1, "seq", "fallback", d, s, 0))
    else:
        ap.error("--mode robust needs --variant")

    audio = {d: {"file": f"{d}.mp3", "sha256": sha256(args.audio_dir / f"{d}.mp3"),
                 "duration_s": duration(args.audio_dir / f"{d}.mp3")} for d in recordings}
    env = {"started_utc": now(), "mode": args.mode, "rep": args.rep, "variant": args.variant,
           "profile": args.profile, "order": [w[0] for w in work], "host": socket.gethostname(),
           "os": platform.platform(), "scheduler": scheduler(), "cpu": cpu_info(), "gpu": gpu_info()}
    env["software"] = software(args.model_dir, args.revision)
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

    def prepare(d: str, speed: str, wav: Path) -> float:
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(args.audio_dir / f"{d}.mp3")]
        filt = tempo_filter(speed)
        if filt:
            cmd += ["-filter:a", filt]
        cmd += ["-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(wav)]
        t = time.perf_counter()
        subprocess.run(cmd, check=True)
        return time.perf_counter() - t

    # Warm-up of every method and variant used, on 30 s of silence and 60 s of speech; not timed, not recorded.
    t0 = time.perf_counter()
    clip = args.tmp_dir / "warmup.wav"
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-t", "60", "-i", str(args.audio_dir / f"{recordings[0]}.mp3"),
         "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(clip)])
    warm, _ = sf.read(clip, dtype="float32")
    clip.unlink()
    for m, v in sorted({(w[2], w[3]) for w in work}):
        asr({"raw": np.zeros(SR * 30, dtype=np.float32), "sampling_rate": SR}, **call_kwargs(m, v))
        asr({"raw": warm, "sampling_rate": SR}, **call_kwargs(m, v))
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t0

    runs_path = args.out_dir / "runs.csv"
    done = set()
    if runs_path.exists():
        with runs_path.open(newline="") as fh:
            done = {r["run_id"] for r in csv.DictReader(fh)}
    else:
        with runs_path.open("w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n").writeheader()
    env["runs_already_done"] = len(done)
    order = len(done)

    for run_id, rep, method, variant, d, speed, offset in work:
        if run_id in done:
            continue
        order += 1
        started = now()
        wav = args.tmp_dir / f"{run_id}.wav"
        prep_s = prepare(d, speed, wav)
        t0 = time.perf_counter()
        x, sr = sf.read(wav, dtype="float32")
        x = x[int(SR * offset / 1000):]
        load_s = time.perf_counter() - t0
        assert sr == SR
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res = asr({"raw": x, "sampling_rate": SR}, **call_kwargs(method, variant))
        torch.cuda.synchronize()
        asr_s = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        wav.unlink()
        text = res["text"].strip()
        segs = [{"t": list(c.get("timestamp") or []), "text": c.get("text", "")} for c in res.get("chunks", [])]
        (args.out_dir / "hyp" / f"{run_id}.txt").write_text(text + "\n", encoding="utf-8")
        (args.out_dir / "hyp" / f"{run_id}.json").write_text(json.dumps(segs) + "\n", encoding="utf-8")
        row = {"run_order": order, "run_id": run_id, "rep": rep, "method": method, "variant": variant, "docket": d,
               "speed": speed, "offset_ms": offset, "orig_duration_s": f"{audio[d]['duration_s']:.3f}",
               "comp_duration_s": f"{len(x) / SR:.3f}", "prep_s": f"{prep_s:.3f}", "load_s": f"{load_s:.3f}",
               "asr_s": f"{asr_s:.3f}", "total_s": f"{prep_s + load_s + asr_s:.3f}", "n_hyp_words": len(text.split()),
               "n_segments": len(segs), "gpu_peak_mem_gb": f"{peak:.2f}", "started_utc": started,
               "finished_utc": now()}
        with runs_path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n").writerow(row)
        print(json.dumps(row), flush=True)

    if args.mode == "repeat" and args.profile:
        comp_path = args.out_dir / "components.csv"
        cdone = set()
        if comp_path.exists():
            with comp_path.open(newline="") as fh:
                cdone = {r["run_id"] for r in csv.DictReader(fh)}
        else:
            with comp_path.open("w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=COMPONENT_FIELDS, lineterminator="\n").writeheader()
        prof = Profiler(asr.model, torch)
        for d in recordings:
            for s in REPEAT_SPEEDS:
                for m in METHODS:
                    rid = f"prof_{m}_{d}_{s}"
                    if rid in cdone:
                        continue
                    wav = args.tmp_dir / f"{rid}.wav"
                    prepare(d, s, wav)
                    x, _ = sf.read(wav, dtype="float32")
                    wav.unlink()
                    prof.reset()
                    prof.on = True
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    res = asr({"raw": x, "sampling_rate": SR}, **call_kwargs(m, "default"))
                    torch.cuda.synchronize()
                    asr_s = time.perf_counter() - t0
                    prof.on = False
                    dec_s = prof.top_s - prof.enc_in_top_s
                    row = {"run_id": rid, "method": m, "docket": d, "speed": s, "comp_duration_s": f"{len(x) / SR:.3f}",
                           "asr_s": f"{asr_s:.3f}", "encoder_s": f"{prof.enc_s:.3f}", "encoder_calls": prof.enc_calls,
                           "decoder_s": f"{dec_s:.3f}", "decoder_calls": prof.top_calls, "decoder_rows": prof.rows,
                           "other_s": f"{asr_s - prof.enc_s - dec_s:.3f}",
                           "n_hyp_words": len(res["text"].split())}
                    with comp_path.open("a", newline="") as fh:
                        csv.DictWriter(fh, fieldnames=COMPONENT_FIELDS, lineterminator="\n").writerow(row)
                    print(json.dumps(row), flush=True)

    env.update({"finished_utc": now(), "model_load_s": round(load_model_s, 3), "warmup_s": round(warmup_s, 3)})
    env_path.write_text(json.dumps(env, indent=2) + "\n")


if __name__ == "__main__":
    main()
