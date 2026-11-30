#!/bin/bash -l
#SBATCH --job-name=flatland-ecml26
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --account=2026-fall-ds-492-mx6-ds2296

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs "results/$SLURM_JOB_ID"

# 1. Activate the uv environment
source ../../.venv/bin/activate

# 2. Load all POLICY, OBS_BUILDER, checkpoint paths, and ECML_* hyperparameters from Dockerfile
source submission.env

# 3. Override /tmp cache paths from Dockerfile to be job-isolated on Wulver compute nodes
JOB_SCRATCH="${SLURM_TMPDIR:-/tmp/$USER/$SLURM_JOB_ID}"
mkdir -p "$JOB_SCRATCH/matplotlib" "$JOB_SCRATCH/xdg-cache" "$JOB_SCRATCH/pycache"
export MPLCONFIGDIR="$JOB_SCRATCH/matplotlib"
export XDG_CACHE_HOME="$JOB_SCRATCH/xdg-cache"
export PYTHONPYCACHEPREFIX="$JOB_SCRATCH/pycache"

# 4. Ensure repo root is importable (replaces Docker WORKDIR) and prevent thread oversubscription
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy

# 5. Run the trajectory generator
flatland-trajectory-generate-from-policy \
  --data-dir "$SLURM_SUBMIT_DIR/results/$SLURM_JOB_ID" \
  --rewards flatland.envs.rewards.ECML2026Rewards

