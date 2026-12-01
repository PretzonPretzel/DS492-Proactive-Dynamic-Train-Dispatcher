#!/bin/bash -l
#SBATCH --job-name=full-run
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --account=2026-fall-ds-492-mx6-ds2296

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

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

# 5. Empty and re-create local output and analysis folders (matching the Docker workflow)
# Tip: Replace 'outputs'/'analysis' with 'outputs_$SLURM_JOB_ID'/'analysis_$SLURM_JOB_ID' if running concurrent jobs
rm -rf "$SLURM_SUBMIT_DIR/outputs" "$SLURM_SUBMIT_DIR/analysis"
mkdir -p "$SLURM_SUBMIT_DIR/outputs" "$SLURM_SUBMIT_DIR/analysis"

# 6. Step 1: Generate trajectories from metadata (replaces first docker run)
flatland-trajectory-generate-from-metadata \
  --metadata-csv "$SLURM_SUBMIT_DIR/scenarios/debug-environments/metadata.csv" \
  --data-dir "$SLURM_SUBMIT_DIR/outputs"

# 7. Step 2: Run trajectory analysis to generate the CSV report (replaces second docker run)
flatland-trajectory-analysis \
  --root-data-dir "$SLURM_SUBMIT_DIR/outputs" \
  --output-dir "$SLURM_SUBMIT_DIR/analysis"

# 8. Print the summary report into the SLURM stdout log
ls -al "$SLURM_SUBMIT_DIR/analysis"
cat "$SLURM_SUBMIT_DIR/analysis/all_trains_arrived.csv"
