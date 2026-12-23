#!/bin/bash
# GPU job for the diagnostic runs (tools/asr_diag.py) on one L40S, the GPU type of D-008 and D-009:
#   MODE=trace     D-011: 3 recordings x 4 speed factors x sequential and chunked batch-16 decoding, each in a plain
#                  pass, a CUDA-event pass (encoder calls, callers, chunks) and a pass with the D-008 profiler (72 runs)
#   MODE=encrows   D-014: the event pass only, sequential and chunked batch-16 at 1.0x and 2.0x, with the rows and
#                  frames of every encoder call (12 runs)
#   MODE=fallback  D-012: sequential decoding with temperature fallback, counting the windows decoded again, and the
#                  same settings without the fallback in one shuffled order (24 runs)
# Resubmitting skips finished runs.
#SBATCH -J asr-tc-diag
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:55:00
set -euo pipefail
: "${WORK:?}" "${PY:?}" "${REVISION:?}" "${MODE:?trace, encrows or fallback}" "${OUT:?output dir name under WORK}"
module load python/3.13.5
FF=/shared/EL9/explorer/FFmpeg/7.1.1
export PATH="$FF/bin:$PATH" LD_LIBRARY_PATH="$FF/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$WORK/hf-cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SNAP="$WORK/hf-cache/hub/models--openai--whisper-large-v3-turbo/snapshots/$REVISION"
echo "job $SLURM_JOB_ID ($MODE) on $(hostname) started $(date -Is)"
ffmpeg -version | head -1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
lscpu | grep -E "^(Model name|CPU\(s\)|Thread|Core|Socket)" || true
O="$WORK/$OUT"
mkdir -p "$O"
( while true; do
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits >> "$O/gpu-$SLURM_JOB_ID.csv" 2>/dev/null || true
    sleep 10
  done ) >/dev/null 2>&1 &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null || true' EXIT
"$PY" "$WORK/tools/asr_diag.py" --mode "$MODE" --audio-dir "$WORK/audio" --tmp-dir "$WORK/tmp-$OUT" --out-dir "$O" \
  --model-dir "$SNAP" --revision "$REVISION"
"$PY" -m pip freeze > "$O/pip-freeze-$SLURM_JOB_ID.txt" 2>/dev/null || true
echo "done $(date -Is)"
