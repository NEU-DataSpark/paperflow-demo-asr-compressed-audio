#!/bin/bash
# GPU job: all 21 runs (3 recordings x 7 speed factors) of D-001 in one job on one L40S, so every speed factor
# is measured on the same GPU, CPU and software. Expected run time about 15 min; resubmitting skips finished runs.
#SBATCH -J asr-tc-run
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:55:00
set -euo pipefail
: "${WORK:?pass --env WORK=<task dir>}" "${PY:?pass --env PY=<python>}" "${REVISION:?pass --env REVISION=<sha>}"
# The venv needs libpython from the python module. The FFmpeg module declares a conflict with python, so its
# paths are added by hand (the same two paths the module prepends).
module load python/3.13.5
FF=/shared/EL9/explorer/FFmpeg/7.1.1
export PATH="$FF/bin:$PATH" LD_LIBRARY_PATH="$FF/lib:${LD_LIBRARY_PATH:-}"
ffmpeg -version | head -1
export HF_HOME="$WORK/hf-cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SNAP="$WORK/hf-cache/hub/models--openai--whisper-large-v3-turbo/snapshots/$REVISION"
echo "job $SLURM_JOB_ID on $(hostname) started $(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
lscpu | grep -E "^(Model name|CPU\(s\)|Thread|Core|Socket)" || true

mkdir -p "$WORK/out"
# GPU utilisation and memory every 10 s, kept next to the results.
( while true; do
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits >> "$WORK/out/gpu-$SLURM_JOB_ID.csv" 2>/dev/null || true
    sleep 10
  done ) >/dev/null 2>&1 &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null || true' EXIT

"$PY" "$WORK/tools/run_asr.py" --audio-dir "$WORK/audio" --out-dir "$WORK/out" --tmp-dir "$WORK/tmp" \
  --model-dir "$SNAP" --revision "$REVISION"
"$PY" -m pip freeze > "$WORK/out/pip-freeze-$SLURM_JOB_ID.txt" 2>/dev/null || true
echo "done $(date -Is)"
