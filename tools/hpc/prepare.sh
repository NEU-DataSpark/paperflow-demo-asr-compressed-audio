#!/bin/bash
# CPU job body (submitted with `invoke hpc.cpu`): download the three official MP3s and the pinned model snapshot.
# Writes only under $WORK. Re-running resumes the downloads.
set -euo pipefail
: "${WORK:?}" "${PY:?python of the environment}" "${REVISION:?model revision}"
mkdir -p "$WORK/audio" "$WORK/hf-cache"
cd "$WORK/audio"
for d in 23-1345 23-146 23-824; do
  curl -fL --retry 3 -C - -o "$d.mp3" "https://www.supremecourt.gov/media/audio/mp3files/$d.mp3"
done
sha256sum 23-1345.mp3 23-146.mp3 23-824.mp3 > audio.sha256
cat audio.sha256
HF_HOME="$WORK/hf-cache" "$PY" - "$REVISION" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download("openai/whisper-large-v3-turbo", revision=sys.argv[1],
                         allow_patterns=["*.json", "*.txt", "model.safetensors"])
print("snapshot", path)
PYEOF
echo "prepare done $(date -Is)"
