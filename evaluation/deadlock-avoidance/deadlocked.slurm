#!/bin/bash
#SBATCH --job-name=flatland-dla-grid
#SBATCH --output=logs/flatland_%A_%a.out
#SBATCH --error=logs/flatland_%A_%a.err
#SBATCH --array=0-49              # Matches 50 rows in metadata.csv (0 to N-1)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-492-mx6-ds2296

module purge
module load easybuild wulver slurm/wulver
module load GCCcore/13.3.0
module load Python/3.12.3

REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
source "$REPO_ROOT/.venv/bin/activate"

export MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy

OUT_DIR="$SLURM_SUBMIT_DIR/output_grid"
mkdir -p logs "$OUT_DIR"

TMP_META="$SLURM_SUBMIT_DIR/logs/meta_${SLURM_ARRAY_TASK_ID}.csv"

python -c "
import pandas as pd
df = pd.read_csv('$SLURM_SUBMIT_DIR/metadata.csv')
df.iloc[[$SLURM_ARRAY_TASK_ID]].to_csv('$TMP_META', index=False)
"

PYTHONPATH="$REPO_ROOT:$SLURM_SUBMIT_DIR" flatland-trajectory-generate-from-metadata \
  --metadata-csv "$TMP_META" \
  --data-dir "$OUT_DIR" \
  --policy-pkg flatland_baselines.deadlock_avoidance_heuristic.policy.deadlock_avoidance_policy \
  --policy-cls DeadLockAvoidancePolicy \
  --obs-builder-pkg flatland_baselines.deadlock_avoidance_heuristic.observation.full_env_observation \
  --obs-builder-cls FullEnvObservation

rm -f "$TMP_META"
