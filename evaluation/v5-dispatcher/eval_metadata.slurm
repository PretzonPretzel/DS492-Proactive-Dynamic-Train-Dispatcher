#!/bin/bash -l
#SBATCH --job-name=eval_metadata
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=course          # Switch to 'gpu' if your policy uses CUDA for .pt inference
#SBATCH --qos=course               # Adjust to your Wulver allocation QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --account=2026-fall-ds-492-mx6-ds2296

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs "results/metadata_$SLURM_JOB_ID"

# 1. Activate the uv environment
source .venv/bin/activate

# 2. Load POLICY, OBS_BUILDER, checkpoint paths, and ECML_* hyperparameters from Dockerfile
source submission.env

# 3. Isolate /tmp cache paths per SLURM job on shared compute nodes
JOB_SCRATCH="${SLURM_TMPDIR:-/tmp/$USER/$SLURM_JOB_ID}"
mkdir -p "$JOB_SCRATCH/matplotlib" "$JOB_SCRATCH/xdg-cache" "$JOB_SCRATCH/pycache"
export MPLCONFIGDIR="$JOB_SCRATCH/matplotlib"
export XDG_CACHE_HOME="$JOB_SCRATCH/xdg-cache"
export PYTHONPYCACHEPREFIX="$JOB_SCRATCH/pycache"

# 4. Replicate Docker WORKDIR import behavior and prevent CPU thread contention
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy

# 5. Run metadata evaluation (replacing Docker's -v mount and /tmp output dir with local paths)
flatland-trajectory-generate-from-metadata \
  --metadata-csv "$SLURM_SUBMIT_DIR/scenarios/debug-environments/metadata.csv" \
  --data-dir "$SLURM_SUBMIT_DIR/results/metadata_$SLURM_JOB_ID"
