#!/bin/bash
# CPU job body (submitted with `invoke hpc.cpu`): build the study's own Python environment in $WORK/venv.
set -euo pipefail
: "${WORK:?}"
module load python/3.13.5
python3 -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install --no-cache-dir --upgrade pip
"$WORK/venv/bin/python" -m pip install --no-cache-dir -r "$WORK/tools/hpc/requirements.txt"
"$WORK/venv/bin/python" -m pip freeze > "$WORK/venv/freeze.txt"
"$WORK/venv/bin/python" -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__)"
du -sh "$WORK/venv"
echo "venv done $(date -Is)"
