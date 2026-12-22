#!/bin/bash
# CPU job (D-005, H-002 Q-003): time one ffmpeg process against 2, 4 and 8 parallel segments, 3 recordings x
# 3 speed factors x 4 segment counts x 5 repetitions, then keep the 2.0x WAVs (1, 4, 8 segments) for D-006.
# 8 cores are reserved so 8 segments each get a core. Work files on node-local disk. Expected about 15 min.
#SBATCH -J asr-tc-split
#SBATCH -p short
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=8G
#SBATCH -t 01:00:00
set -euo pipefail
: "${WORK:?pass --env WORK=<task dir>}"
module load python/3.13.5
FF=/shared/EL9/explorer/FFmpeg/7.1.1
export PATH="$FF/bin:$PATH" LD_LIBRARY_PATH="$FF/lib:${LD_LIBRARY_PATH:-}"
echo "job $SLURM_JOB_ID on $(hostname) started $(date -Is) cpus=${SLURM_CPUS_PER_TASK:-1}"
ffmpeg -version | head -1
lscpu | grep -E "^(Model name|CPU\(s\)|Thread|Core|Socket)" || true
LOCAL="${TMPDIR:-/tmp}/asr-tc-split-$SLURM_JOB_ID"
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
df -h "$LOCAL" | tail -1
python3 -I "$WORK/tools/tempo_split.py" --audio-dir "$WORK/audio" --out-dir "$WORK/out-d005" \
  --tmp-dir "$LOCAL" --keep-dir "$WORK/wav-d006" --reps 5
echo "done $(date -Is)"
