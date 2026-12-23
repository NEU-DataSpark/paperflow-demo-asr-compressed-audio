#!/bin/bash
# GPU job for the revision runs (tools/asr_revision.py) on one L40S, the GPU type of D-001 and D-007:
#   MODE=repeat REP=<n> [PROFILE=1]  D-008: one repetition of sequential, chunked batch-16 and chunked batch-64
#                                    decoding in one job (36 runs); PROFILE=1 adds the encoder/decoder pass
#   MODE=robust VARIANT=offsets      D-009: sequential decoding with 0-40 ms dropped from the start (45 runs)
#   MODE=robust VARIANT=fallback     D-009: sequential decoding with temperature fallback (12 runs)
# Resubmitting skips finished runs.
#SBATCH -J asr-tc-rev
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:55:00
set -euo pipefail
: "${WORK:?}" "${PY:?}" "${REVISION:?}" "${MODE:?repeat or robust}" "${OUT:?output dir name under WORK}"
module load python/3.13.5
FF=/shared/EL9/explorer/FFmpeg/7.1.1
export PATH="$FF/bin:$PATH" LD_LIBRARY_PATH="$FF/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$WORK/hf-cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SNAP="$WORK/hf-cache/hub/models--openai--whisper-large-v3-turbo/snapshots/$REVISION"
echo "job $SLURM_JOB_ID ($MODE ${REP:-} ${VARIANT:-} ${PROFILE:-}) on $(hostname) started $(date -Is)"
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
ARGS=(--mode "$MODE" --audio-dir "$WORK/audio" --tmp-dir "$WORK/tmp-$OUT" --out-dir "$O" --model-dir "$SNAP" --revision "$REVISION")
if [ "$MODE" = repeat ]; then
  ARGS+=(--rep "${REP:?}")
  [ "${PROFILE:-0}" = 1 ] && ARGS+=(--profile)
else
  ARGS+=(--variant "${VARIANT:?offsets or fallback}")
fi
"$PY" "$WORK/tools/asr_revision.py" "${ARGS[@]}"
"$PY" -m pip freeze > "$O/pip-freeze-$SLURM_JOB_ID.txt" 2>/dev/null || true
echo "done $(date -Is)"
