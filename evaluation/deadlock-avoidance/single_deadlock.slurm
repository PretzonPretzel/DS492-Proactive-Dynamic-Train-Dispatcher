#!/bin/bash
#SBATCH --job-name=flatland-deadlock
#SBATCH --output=logs/flatland_%j.out
#SBATCH --error=logs/flatland_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-492-mx6-ds2296

# 1. Keep Wulver's EasyBuild environment intact and load Python/3.12.3
module purge
module load easybuild wulver slurm/wulver
module load GCCcore/13.3.0
module load Python/3.12.3

# 2. Resolve repo root (two directories up) and activate .venv
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
source "$REPO_ROOT/.venv/bin/activate"

# 3. Headless display settings
export MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy

# 4. Prepare directories
mkdir -p logs
mkdir -p "$SLURM_SUBMIT_DIR/output"

# 5. Execute trajectory generation
PYTHONPATH="$REPO_ROOT:$SLURM_SUBMIT_DIR" flatland-trajectory-generate-from-policy \
  --policy-pkg flatland_baselines.deadlock_avoidance_heuristic.policy.deadlock_avoidance_policy \
  --policy-cls DeadLockAvoidancePolicy \
  --obs-builder-pkg flatland_baselines.deadlock_avoidance_heuristic.observation.full_env_observation \
  --obs-builder-cls FullEnvObservation \
  --seed 42 \
  --data-dir "$SLURM_SUBMIT_DIR/output"
