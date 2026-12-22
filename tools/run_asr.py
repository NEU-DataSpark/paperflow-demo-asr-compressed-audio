#!/usr/bin/env python3
"""Time-compress each recording with ffmpeg atempo and transcribe it with whisper-large-v3-turbo (D-001).

Runs inside one Slurm GPU job (tools/hpc/run_asr.sbatch), so every speed factor is measured on the same GPU,
CPU and software. For each recording and speed factor it:

1. converts the MP3 into a 16 kHz mono WAV, time-compressed with ffmpeg `atempo` (pitch kept). Factors above
   2.0 chain two `atempo` filters of the square root of the factor, because one filter above 2 skips samples.
   The 1.0x copy goes through the same conversion without `atempo`. This step is timed as `prep_s`.
2. reads the WAV (`load_s`) and transcribes it as long-form audio with the Hugging Face pipeline (sequential
   30 s windows with timestamps, which is Whisper's own long-form method), fp16, English, greedy decoding,
   no temperature fallback (`asr_s`, CUDA synchronized before and after).

Outputs, written as each run finishes so a stopped job keeps its finished runs and a rerun skips them:
  <out>/runs.csv               one row per recording and speed factor
  <out>/hyp/<docket>_<speed>.txt  hypothesis text
  <out>/env-<job id>.json      hardware, scheduler and software of the job (written at start, completed at end)

Usage: python run_asr.py --audio-dir DIR --out-dir DIR --tmp-dir DIR --model-dir SNAPSHOT [--revision SHA]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RECORDINGS = ["23-1345", "23-146", "23-824"]
SPEEDS = ["1.0", "1.25", "1.5", "1.75", "2.0", "2.5", "3.0"]
SR = 16000
FIELDS = ["run_order", "docket", "speed", "orig_duration_s", "comp_duration_s", "prep_s", "load_s", "asr_s",
          "total_s", "rtf_orig", "n_hyp_words", "gpu_peak_mem_gb", "started_utc", "finished_utc"]
GENERATE = {"language": "en", "task": "transcribe", "num_beams": 1, "do_sample": False}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def tempo_filter(speed: str) -> str | None:
    f = float(speed)
    if f == 1.0:
        return None
    if f <= 2.0:
        return f"atempo={f}"
    r = math.sqrt(f)
    return f"atempo={r:.10f},atempo={r:.10f}"


def duration(path: Path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]))


def cpu_info() -> dict:
    model = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    mem_kb = next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal"))
    return {"model": model, "logical_cpus_on_node": os.cpu_count(), "cpus_usable_by_job": len(os.sched_getaffinity(0)),
            "node_mem_total_gb": round(mem_kb / 1e6, 1)}


def gpu_info() -> dict:
    q = "name,driver_version,memory.total,pci.bus_id,power.limit,clocks.max.sm"
    out = run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"])
    return {"nvidia_smi": [dict(zip(q.split(","), [v.strip() for v in row.split(",")])) for row in out.splitlines()]}


def software(model_dir: Path, revision: str) -> dict:
    import importlib.metadata as md

    import torch
    pkgs = {p: md.version(p) for p in ["torch", "transformers", "numpy", "soundfile", "accelerate", "huggingface_hub",
                                       "tokenizers", "safetensors"]}
    weights = model_dir / "model.safetensors"
    return {
        "python": sys.version.split()[0], "executable": sys.executable, "packages": pkgs,
        "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "ffmpeg": run(["ffmpeg", "-version"]).splitlines()[0],
        "model": {"id": "openai/whisper-large-v3-turbo", "revision": revision, "snapshot_dir": str(model_dir),
                  "model_safetensors_sha256": sha256(weights)},
        "script_sha256": sha256(Path(__file__)),
        "generate_kwargs": GENERATE, "long_form": "sequential (return_timestamps=True)", "dtype": "float16",
    }


def scheduler() -> dict:
    keys = ["SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
            "SLURM_MEM_PER_NODE", "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE", "CUDA_VISIBLE_DEVICES", "SLURM_SUBMIT_HOST"]
    return {k: os.environ.get(k) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--revision", default="")
    ap.add_argument("--recordings", default=",".join(RECORDINGS))
    ap.add_argument("--speeds", default=",".join(SPEEDS))
    args = ap.parse_args()
    recordings, speeds = args.recordings.split(","), args.speeds.split(",")
    (args.out_dir / "hyp").mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    env = {"started_utc": now(), "host": socket.gethostname(), "os": platform.platform(), "scheduler": scheduler(),
           "cpu": cpu_info(), "gpu": gpu_info()}
    env["software"] = software(args.model_dir, args.revision)
    env["audio"] = {d: {"file": f"{d}.mp3", "sha256": sha256(args.audio_dir / f"{d}.mp3"),
                        "duration_s": duration(args.audio_dir / f"{d}.mp3")} for d in recordings}
    env_path = args.out_dir / f"env-{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    env_path.write_text(json.dumps(env, indent=2) + "\n")

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import pipeline

    t0 = time.perf_counter()
    asr = pipeline("automatic-speech-recognition", model=str(args.model_dir), dtype=torch.float16, device="cuda:0")
    load_model_s = time.perf_counter() - t0
    # Warm-up on 30 s of silence and 30 s of the first recording; not timed, not recorded.
    t0 = time.perf_counter()
    asr({"raw": np.zeros(SR * 30, dtype=np.float32), "sampling_rate": SR}, generate_kwargs=GENERATE, return_timestamps=True)
    clip = args.tmp_dir / "warmup.wav"
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-t", "30", "-i", str(args.audio_dir / f"{recordings[0]}.mp3"),
         "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(clip)])
    audio, _ = sf.read(clip, dtype="float32")
    asr({"raw": audio, "sampling_rate": SR}, generate_kwargs=GENERATE, return_timestamps=True)
    clip.unlink()
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t0

    runs_path = args.out_dir / "runs.csv"
    done = set()
    if runs_path.exists():
        with runs_path.open(newline="") as fh:
            done = {(r["docket"], r["speed"]) for r in csv.DictReader(fh)}
    else:
        with runs_path.open("w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n").writeheader()

    env["runs_already_done"] = len(done)
    order = len(done)
    for docket in recordings:
        src = args.audio_dir / f"{docket}.mp3"
        orig = env["audio"][docket]["duration_s"]
        for speed in speeds:
            if (docket, speed) in done:
                continue
            order += 1
            started = now()
            wav = args.tmp_dir / f"{docket}_{speed}.wav"
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src)]
            filt = tempo_filter(speed)
            if filt:
                cmd += ["-filter:a", filt]
            cmd += ["-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(wav)]
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True)
            prep_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            audio, sr = sf.read(wav, dtype="float32")
            load_s = time.perf_counter() - t0
            assert sr == SR
            comp = len(audio) / SR

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            out = asr({"raw": audio, "sampling_rate": SR}, generate_kwargs=GENERATE, return_timestamps=True)
            torch.cuda.synchronize()
            asr_s = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 1e9

            text = out["text"].strip()
            (args.out_dir / "hyp" / f"{docket}_{speed}.txt").write_text(text + "\n", encoding="utf-8")
            wav.unlink()
            total = prep_s + load_s + asr_s
            row = {"run_order": order, "docket": docket, "speed": speed, "orig_duration_s": f"{orig:.3f}",
                   "comp_duration_s": f"{comp:.3f}", "prep_s": f"{prep_s:.3f}", "load_s": f"{load_s:.3f}",
                   "asr_s": f"{asr_s:.3f}", "total_s": f"{total:.3f}", "rtf_orig": f"{total / orig:.5f}",
                   "n_hyp_words": len(text.split()), "gpu_peak_mem_gb": f"{peak:.2f}", "started_utc": started,
                   "finished_utc": now()}
            with runs_path.open("a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n").writerow(row)
            print(json.dumps(row), flush=True)

    env.update({"finished_utc": now(), "model_load_s": round(load_model_s, 3), "warmup_s": round(warmup_s, 3)})
    env_path.write_text(json.dumps(env, indent=2) + "\n")


if __name__ == "__main__":
    main()
