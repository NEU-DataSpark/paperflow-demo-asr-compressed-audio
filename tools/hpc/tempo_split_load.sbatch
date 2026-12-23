#!/bin/bash
# CPU job (D-013): the D-005 timing of one ffmpeg process against 2, 4 and 8 parallel segments (tools/tempo_split.py,
# unchanged, 5 repetitions), with a record of how busy the node was: every 5 s the node's load average, the number
# of running processes, and the mean clock of this job's cores and of all cores; at start and end the node's
# allocated and total CPUs and its CPU load as Slurm reports them (no other user's job or name is recorded).
# Submitted to several nodes of the same CPU model, one job each. Expected about 10 min.
#SBATCH -J asr-tc-split-load
#SBATCH -p short
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=8G
#SBATCH -t 00:40:00
set -euo pipefail
: "${WORK:?pass --env WORK=<task dir>}" "${OUT:?output dir name under WORK}"
module load python/3.13.5
FF=/shared/EL9/explorer/FFmpeg/7.1.1
export PATH="$FF/bin:$PATH" LD_LIBRARY_PATH="$FF/lib:${LD_LIBRARY_PATH:-}"
H=$(hostname -s)
echo "job $SLURM_JOB_ID on $H started $(date -Is) cpus=${SLURM_CPUS_PER_TASK:-1}"
ffmpeg -version | head -1
lscpu | grep -E "^(Model name|CPU\(s\)|Thread|Core|Socket)" || true
O="$WORK/$OUT"
LOCAL="${TMPDIR:-/tmp}/asr-tc-split-$SLURM_JOB_ID"
mkdir -p "$O" "$LOCAL"
MINE=$(taskset -cp $$ | sed 's/.*: //')
echo "job cores: $MINE"
node_state() {  # stage, then the node's CPUAlloc, CPUTot and CPULoad from Slurm
  scontrol show node "$H" | tr ' ' '\n' | grep -E '^(CPUAlloc|CPUTot|CPULoad)=' | paste -sd, | sed "s/^/$1,$(date -u +%FT%TZ),/"
}
echo "stage,utc,node" > "$O/node-$SLURM_JOB_ID.csv"
node_state start >> "$O/node-$SLURM_JOB_ID.csv"
python3 -I - "$MINE" > "$O/load-$SLURM_JOB_ID.csv" <<'PY' &
import sys, time, datetime
def cores(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out
mine = cores(sys.argv[1])
print("utc,load1,load5,load15,running,mhz_job_cores,mhz_all_cores", flush=True)
while True:
    l1, l5, l15, run, _ = open("/proc/loadavg").read().split()
    mhz, cpu = {}, None
    for line in open("/proc/cpuinfo"):
        if line.startswith("processor"):
            cpu = int(line.split(":")[1])
        elif line.startswith("cpu MHz"):
            mhz[cpu] = float(line.split(":")[1])
    job = [v for k, v in mhz.items() if k in mine]
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{now},{l1},{l5},{l15},{run.split('/')[0]},{sum(job) / max(len(job), 1):.0f},"
          f"{sum(mhz.values()) / max(len(mhz), 1):.0f}", flush=True)
    time.sleep(5)
PY
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true; rm -rf "$LOCAL"' EXIT
df -h "$LOCAL" | tail -1
python3 -I "$WORK/tools/tempo_split.py" --audio-dir "$WORK/audio" --out-dir "$O" \
  --tmp-dir "$LOCAL/work" --keep-dir "$LOCAL/keep" --reps 5
node_state end >> "$O/node-$SLURM_JOB_ID.csv"
echo "done $(date -Is)"
