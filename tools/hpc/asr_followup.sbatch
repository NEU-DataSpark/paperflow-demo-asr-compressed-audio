#!/bin/bash
# GPU job for the follow-up recognition runs on one L40S:
#   MODE=wavs     D-006: the 2.0x WAVs made with 1, 4 and 8 segments (9 runs), decoding as in D-001
#   MODE=chunked  D-007: 3 recordings x 1.0, 1.25, 1.5, 2.0x with chunked batched decoding (12 runs)
# Resubmitting skips finished runs.
#SBATCH -J asr-tc-follow
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:55:00
set -euo pipefail
: "${WORK:?}" "${PY:?}" "${REVISION:?}" "${MODE:?wavs or chunked}" "${OUT:?output dir name under WORK}"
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
if [ "$MODE" = wavs ]; then
  "$PY" "$WORK/tools/asr_followup.py" --mode wavs --wav-dir "$WORK/wav-d006" --out-dir "$O" \
    --model-dir "$SNAP" --revision "$REVISION"
else
  "$PY" "$WORK/tools/asr_followup.py" --mode chunked --audio-dir "$WORK/audio" --tmp-dir "$WORK/tmp-$OUT" \
    --out-dir "$O" --model-dir "$SNAP" --revision "$REVISION"
fi
"$PY" -m pip freeze > "$O/pip-freeze-$SLURM_JOB_ID.txt" 2>/dev/null || true
echo "done $(date -Is)"
