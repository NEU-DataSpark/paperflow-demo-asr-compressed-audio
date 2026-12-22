#!/usr/bin/env python3
"""Time the time-compression step, one ffmpeg process versus 2, 4 or 8 parallel segments (D-005, H-002 Q-003).

Runs inside one Slurm CPU job (tools/hpc/tempo_split.sbatch). Only the Python standard library and ffmpeg are used.
One run turns one MP3 into a 16 kHz mono pcm_s16le WAV at one speed factor, exactly as run_asr.py prepares the audio:

- segments = 1: one ffmpeg process on the whole file (`-i mp3 [-filter:a atempo] -ac 1 -ar 16000`), as in D-001.
- segments = N > 1: the input timeline is cut into N equal parts. N ffmpeg processes start at once, each with
  accurate input seeking (`-ss start -t length` before `-i`) and the same filter and output format, then one
  more ffmpeg joins the N WAVs with the concat demuxer without re-encoding (`-c copy`).

The wall time covers the whole run, from starting the first process until the final WAV is written. Every
(recording, speed, segments) configuration is run REPS times; each repetition goes through all configurations
in a new order shuffled with a fixed seed, so slow periods of the node do not fall on one configuration.
Work files go to --tmp-dir (node-local disk), so the shared file system does not enter the timing.

After the timing, the 2.0x WAVs made with 1, 4 and 8 segments are written once more, untimed, to --keep-dir
for the recognition job of D-006, with their SHA-256 in keep.sha256.

Outputs:
  <out>/runs.csv            one row per timed run
  <out>/env-<job id>.json   hardware, scheduler and software
  <keep>/<docket>_2.0_s<N>.wav and <keep>/keep.sha256

Usage: python3 tempo_split.py --audio-dir DIR --out-dir DIR --tmp-dir DIR --keep-dir DIR [--reps 5]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

RECORDINGS = ["23-1345", "23-146", "23-824"]
SPEEDS = ["1.5", "2.0", "3.0"]
SEGMENTS = [1, 2, 4, 8]
KEEP_SPEED, KEEP_SEGMENTS = "2.0", [1, 4, 8]
SR = 16000
SEED = 20261221
FIELDS = ["run_order", "rep", "docket", "speed", "segments", "wall_s", "out_samples", "out_duration_s",
          "started_utc"]


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def out(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def tempo_filter(speed: str) -> list[str]:
    f = float(speed)
    if f == 1.0:
        return []
    if f <= 2.0:
        return ["-filter:a", f"atempo={f}"]
    r = math.sqrt(f)
    return ["-filter:a", f"atempo={r:.10f},atempo={r:.10f}"]


def duration(path: Path) -> float:
    return float(out(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]))


FF = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
FMT = ["-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le"]


def make(src: Path, dur: float, speed: str, n: int, dst: Path, work: Path) -> None:
    """Write the time-compressed WAV of src to dst using n segments (n = 1: one process)."""
    if n == 1:
        subprocess.run(FF + ["-i", str(src)] + tempo_filter(speed) + FMT + [str(dst)], check=True)
        return
    cuts = [round(dur * i / n, 3) for i in range(n)] + [None]
    procs, parts = [], []
    for i in range(n):
        part = work / f"part{i:02d}.wav"
        length = [] if cuts[i + 1] is None else ["-t", f"{cuts[i + 1] - cuts[i]:.3f}"]
        cmd = FF + ["-ss", f"{cuts[i]:.3f}"] + length + ["-i", str(src)] + tempo_filter(speed) + FMT + [str(part)]
        procs.append(subprocess.Popen(cmd))
        parts.append(part)
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {p.args}")
    listing = work / "parts.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in parts))
    subprocess.run(FF + ["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(dst)], check=True)
    for p in parts:
        p.unlink()
    listing.unlink()


def samples(path: Path) -> int:
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        return w.getnframes()


def env_info(audio: dict, reps: int) -> dict:
    model = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                  if l.startswith("model name")), "")
    mem_kb = next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal"))
    keys = ["SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
            "SLURM_MEM_PER_NODE", "SLURM_SUBMIT_HOST", "TMPDIR"]
    return {"started_utc": now(), "host": socket.gethostname(), "os": platform.platform(),
            "scheduler": {k: os.environ.get(k) for k in keys},
            "cpu": {"model": model, "logical_cpus_on_node": os.cpu_count(),
                    "cpus_usable_by_job": len(os.sched_getaffinity(0)), "node_mem_total_gb": round(mem_kb / 1e6, 1)},
            "software": {"python": sys.version.split()[0], "ffmpeg": out(["ffmpeg", "-version"]).splitlines()[0],
                         "ffmpeg_path": shutil.which("ffmpeg"), "script_sha256": sha256(Path(__file__))},
            "design": {"speeds": SPEEDS, "segments": SEGMENTS, "reps": reps, "seed": SEED,
                       "order": "every repetition runs all configurations in a new shuffled order"},
            "audio": audio}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--keep-dir", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    for d in (args.out_dir, args.tmp_dir, args.keep_dir):
        d.mkdir(parents=True, exist_ok=True)

    audio = {}
    for d in RECORDINGS:
        src = args.audio_dir / f"{d}.mp3"
        local = args.tmp_dir / src.name           # read the MP3 from node-local disk, like the outputs
        shutil.copyfile(src, local)
        audio[d] = {"file": src.name, "sha256": sha256(local), "duration_s": duration(local)}
    env = env_info(audio, args.reps)
    env_path = args.out_dir / f"env-{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    env_path.write_text(json.dumps(env, indent=2) + "\n")

    configs = [(d, s, n) for d in RECORDINGS for s in SPEEDS for n in SEGMENTS]
    rng = random.Random(SEED)
    runs_path = args.out_dir / "runs.csv"
    with runs_path.open("w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n").writeheader()
    # One untimed pass over the first configuration warms the page cache and the ffmpeg binary.
    make(args.tmp_dir / f"{RECORDINGS[0]}.mp3", audio[RECORDINGS[0]]["duration_s"], "2.0", 1,
         args.tmp_dir / "warmup.wav", args.tmp_dir)
    order = 0
    for rep in range(1, args.reps + 1):
        rng.shuffle(configs)
        for d, s, n in configs:
            order += 1
            dst = args.tmp_dir / "out.wav"
            started = now()
            t0 = time.perf_counter()
            make(args.tmp_dir / f"{d}.mp3", audio[d]["duration_s"], s, n, dst, args.tmp_dir)
            wall = time.perf_counter() - t0
            k = samples(dst)
            dst.unlink()
            row = {"run_order": order, "rep": rep, "docket": d, "speed": s, "segments": n, "wall_s": f"{wall:.4f}",
                   "out_samples": k, "out_duration_s": f"{k / SR:.3f}", "started_utc": started}
            with runs_path.open("a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n").writerow(row)
            print(json.dumps(row), flush=True)

    lines = []
    for d in RECORDINGS:
        for n in KEEP_SEGMENTS:
            dst = args.keep_dir / f"{d}_{KEEP_SPEED}_s{n}.wav"
            make(args.tmp_dir / f"{d}.mp3", audio[d]["duration_s"], KEEP_SPEED, n, dst, args.tmp_dir)
            lines.append(f"{sha256(dst)}  {dst.name}  samples={samples(dst)}\n")
    (args.keep_dir / "keep.sha256").write_text("".join(lines))
    env["finished_utc"] = now()
    env_path.write_text(json.dumps(env, indent=2) + "\n")


if __name__ == "__main__":
    main()
