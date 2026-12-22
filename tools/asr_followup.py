#!/usr/bin/env python3
"""Recognition runs for the follow-up hypotheses H-002 (D-006) and H-003 (D-007) with whisper-large-v3-turbo.

Runs inside one Slurm GPU job each (tools/hpc/asr_followup.sbatch). It reuses the helpers of run_asr.py (same
directory, unchanged) so the audio preparation and the recorded environment are the same as in D-001.

--mode wavs     (D-006) transcribe ready-made WAVs <docket>_<speed>_s<N>.wav from --wav-dir (the 2.0x audio
                made by tempo_split.py with 1, 4 and 8 segments) with exactly the decoding of D-001: sequential
                long-form (return_timestamps=True), greedy, fp16, English. Timed: load_s, asr_s.
--mode chunked  (D-007) prepare each MP3 at --speeds as in D-001 (timed: prep_s) and transcribe it with chunked
                batched long-form decoding: chunk_length_s=30, batch_size=16, return_timestamps=True, greedy,
                fp16, English. Timed: prep_s, load_s, asr_s (CUDA synchronized).

Outputs (written as each run finishes; a rerun skips finished runs):
  <out>/runs.csv, <out>/hyp/<run id>.txt, <out>/env-<job id>.json

Usage:
  python asr_followup.py --mode wavs --wav-dir DIR --out-dir DIR --model-dir SNAPSHOT [--revision SHA]
  python asr_followup.py --mode chunked --audio-dir DIR --tmp-dir DIR --out-dir DIR --model-dir SNAPSHOT [--revision SHA]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_asr import (GENERATE, RECORDINGS, SR, cpu_info, duration, gpu_info, now, run, scheduler,  # noqa: E402
                     sha256, tempo_filter)

CHUNK_LENGTH_S, BATCH_SIZE = 30, 16
FIELDS = ["run_order", "run_id", "docket", "speed", "segments", "orig_duration_s", "comp_duration_s", "prep_s",
          "load_s", "asr_s", "total_s", "n_hyp_words", "gpu_peak_mem_gb", "started_utc", "finished_utc"]


def software(model_dir: Path, revision: str, mode: str, device: str) -> dict:
    import importlib.metadata as md

    import torch
    pkgs = {p: md.version(p) for p in ["torch", "transformers", "numpy", "soundfile", "accelerate", "huggingface_hub",
                                       "tokenizers", "safetensors"]}
    weights = model_dir / "model.safetensors"
    decoding = ({"long_form": "sequential (return_timestamps=True)"} if mode == "wavs" else
                {"long_form": "chunked batched", "chunk_length_s": CHUNK_LENGTH_S, "batch_size": BATCH_SIZE,
                 "return_timestamps": True})
    return {"python": sys.version.split()[0], "executable": sys.executable, "packages": pkgs,
            "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "ffmpeg": run(["ffmpeg", "-version"]).splitlines()[0],
            "model": {"id": "openai/whisper-large-v3-turbo", "revision": revision, "snapshot_dir": str(model_dir),
                      "model_safetensors_sha256": sha256(weights) if weights.exists() else None},
            "script_sha256": sha256(Path(__file__)),
            "helpers_run_asr_sha256": sha256(Path(__file__).resolve().parent / "run_asr.py"),
            "generate_kwargs": GENERATE, "decoding": decoding, "dtype": "float16" if device != "cpu" else "float32"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["wavs", "chunked"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--revision", default="")
    ap.add_argument("--wav-dir", type=Path)
    ap.add_argument("--audio-dir", type=Path)
    ap.add_argument("--tmp-dir", type=Path)
    ap.add_argument("--recordings", default=",".join(RECORDINGS))
    ap.add_argument("--speeds", default="1.0,1.25,1.5,2.0")
    ap.add_argument("--device", default="cuda:0", help="cpu only for a local smoke test")
    args = ap.parse_args()
    recordings, speeds = args.recordings.split(","), args.speeds.split(",")
    (args.out_dir / "hyp").mkdir(parents=True, exist_ok=True)
    gpu = args.device != "cpu"

    # Work list: (run id, docket, speed, segments, source file)
    work = []
    if args.mode == "wavs":
        for d in recordings:
            for f in sorted(args.wav_dir.glob(f"{d}_*_s*.wav"), key=lambda p: int(p.stem.rsplit("_s", 1)[1])):
                _, speed, seg = f.stem.split("_")
                work.append((f.stem, d, speed, seg[1:], f))
        audio = {f.name: {"sha256": sha256(f)} for *_, f in work}
    else:
        args.tmp_dir.mkdir(parents=True, exist_ok=True)
        for d in recordings:
            for s in speeds:
                work.append((f"{d}_{s}", d, s, "1", args.audio_dir / f"{d}.mp3"))
        audio = {f"{d}.mp3": {"sha256": sha256(args.audio_dir / f"{d}.mp3"),
                              "duration_s": duration(args.audio_dir / f"{d}.mp3")} for d in recordings}

    env = {"started_utc": now(), "mode": args.mode, "host": socket.gethostname(), "os": platform.platform(),
           "scheduler": scheduler(), "cpu": cpu_info(), "gpu": gpu_info() if gpu else None}
    env["software"] = software(args.model_dir, args.revision, args.mode, args.device)
    env["audio"] = audio
    env_path = args.out_dir / f"env-{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    env_path.write_text(json.dumps(env, indent=2) + "\n")

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import pipeline

    def sync() -> None:
        if gpu:
            torch.cuda.synchronize()

    dtype = torch.float16 if gpu else torch.float32
    t0 = time.perf_counter()
    asr = pipeline("automatic-speech-recognition", model=str(args.model_dir), dtype=dtype, device=args.device)
    load_model_s = time.perf_counter() - t0
    kw = {"generate_kwargs": GENERATE, "return_timestamps": True}
    if args.mode == "chunked":
        kw.update(chunk_length_s=CHUNK_LENGTH_S, batch_size=BATCH_SIZE)

    # Warm-up with the same call on 30 s of silence and 60 s of noise-free speech; not timed, not recorded.
    t0 = time.perf_counter()
    asr({"raw": np.zeros(SR * 30, dtype=np.float32), "sampling_rate": SR}, **kw)
    first = work[0][4]
    if args.mode == "wavs":
        warm, _ = sf.read(first, dtype="float32", frames=SR * 60)
    else:
        clip = args.tmp_dir / "warmup.wav"
        run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-t", "60", "-i", str(first), "-ac", "1", "-ar", str(SR),
             "-c:a", "pcm_s16le", str(clip)])
        warm, _ = sf.read(clip, dtype="float32")
        clip.unlink()
    asr({"raw": warm, "sampling_rate": SR}, **kw)
    sync()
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

    for run_id, d, speed, seg, src in work:
        if run_id in done:
            continue
        order += 1
        started = now()
        prep_s, orig = 0.0, ""
        if args.mode == "chunked":
            wav = args.tmp_dir / f"{run_id}.wav"
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src)]
            filt = tempo_filter(speed)
            if filt:
                cmd += ["-filter:a", filt]
            cmd += ["-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(wav)]
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True)
            prep_s = time.perf_counter() - t0
            orig = f"{audio[src.name]['duration_s']:.3f}"
        else:
            wav = src
        t0 = time.perf_counter()
        x, sr = sf.read(wav, dtype="float32")
        load_s = time.perf_counter() - t0
        assert sr == SR
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        sync()
        t0 = time.perf_counter()
        res = asr({"raw": x, "sampling_rate": SR}, **kw)
        sync()
        asr_s = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9 if gpu else 0.0
        text = res["text"].strip()
        (args.out_dir / "hyp" / f"{run_id}.txt").write_text(text + "\n", encoding="utf-8")
        if args.mode == "chunked":
            wav.unlink()
        row = {"run_order": order, "run_id": run_id, "docket": d, "speed": speed, "segments": seg,
               "orig_duration_s": orig, "comp_duration_s": f"{len(x) / SR:.3f}", "prep_s": f"{prep_s:.3f}",
               "load_s": f"{load_s:.3f}", "asr_s": f"{asr_s:.3f}", "total_s": f"{prep_s + load_s + asr_s:.3f}",
               "n_hyp_words": len(text.split()), "gpu_peak_mem_gb": f"{peak:.2f}", "started_utc": started,
               "finished_utc": now()}
        with runs_path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n").writerow(row)
        print(json.dumps(row), flush=True)

    env.update({"finished_utc": now(), "model_load_s": round(load_model_s, 3), "warmup_s": round(warmup_s, 3)})
    env_path.write_text(json.dumps(env, indent=2) + "\n")


if __name__ == "__main__":
    main()
