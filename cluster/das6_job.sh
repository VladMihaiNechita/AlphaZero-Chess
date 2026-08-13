#!/usr/bin/env bash
# Resource selection is deliberately supplied to sbatch after checking live
# availability, for example:
# sbatch -p defq -w node030 -C A6000 --gres=gpu:1 --ntasks=1 \
#   --cpus-per-task=24 --time=10:00:00 --signal=B:TERM@600 \
#   --export=ALL,DAS6_RUN_DIR=/var/scratch/USER/UNIQUE_RUN,DAS6_BASE_PYTHON=/path/python \
#   cluster/das6_job.sh

#SBATCH --job-name=chessbot_az
#SBATCH --ntasks=1
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -Eeuo pipefail
umask 077

: "${DAS6_RUN_DIR:?DAS6_RUN_DIR must name the isolated run root}"
: "${DAS6_BASE_PYTHON:?DAS6_BASE_PYTHON must be an executable Python path}"

case "$DAS6_RUN_DIR" in
  /var/scratch/"$USER"/chessbot_az_*) ;;
  *) echo "Refusing unexpected run root: $DAS6_RUN_DIR" >&2; exit 2 ;;
esac
test -d "$DAS6_RUN_DIR/source"
test -x "$DAS6_BASE_PYTHON"

module load cuda12.6/toolkit/12.6
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SOURCE="$DAS6_RUN_DIR/source"
VENV="$DAS6_RUN_DIR/venv"
ARTIFACTS="$DAS6_RUN_DIR/artifacts"
mkdir -p "$ARTIFACTS" "$DAS6_RUN_DIR/slurm"
cd "$SOURCE"

if test ! -x "$VENV/bin/python"; then
  "$DAS6_BASE_PYTHON" -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/python" -m pip install --disable-pip-version-check -r requirements.txt pytest

"$VENV/bin/python" - <<'PY'
import os
import torch
assert torch.cuda.is_available(), (torch.__version__, torch.version.cuda)
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
name = torch.cuda.get_device_name(0)
assert "A6000" in name, name
print("host", os.uname().nodename)
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("gpu", name)
print("vram_gib", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
PY

"$VENV/bin/python" -m pytest -q

END_TIME=$(scontrol show job -o "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^EndTime=//p')
END_EPOCH=$(date -d "$END_TIME" +%s)
NOW_EPOCH=$(date +%s)
WALL_SECONDS=$((END_EPOCH - NOW_EPOCH))
if (( WALL_SECONDS <= 1200 )); then
  echo "Less than 20 minutes remain in the allocation" >&2
  exit 3
fi

exec "$VENV/bin/python" -u cluster/das6_overnight.py \
  --run-dir "$ARTIFACTS" \
  --initial-checkpoint "$SOURCE/checkpoints/initial-step0200.pt" \
  --wall-seconds "$WALL_SECONDS" \
  --shutdown-margin 600 \
  --workers 12 \
  --games-per-worker 2 \
  --simulations 96 \
  --max-plies 512 \
  --capacity 5000 \
  --train-steps 200 \
  --batch-size 128 \
  --device cuda
