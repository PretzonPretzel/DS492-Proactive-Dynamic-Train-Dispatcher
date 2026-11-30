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

PROJECT_ROOT="/course/2026/fall/ds/492/mx6/ds2296/DS492-Proactive-Dynamic-Train-Dispatcher"
VENV_DIR="${PROJECT_ROOT}/.venv"
VENV_BIN="${VENV_DIR}/bin"
SUBMISSION_PARENT_DIR="${PROJECT_ROOT}/evaluation/v5-dispatcher"

INPUTS_DIR="${SUBMISSION_PARENT_DIR}/scenarios/debug-environments"
METADATA_CSV="${INPUTS_DIR}/metadata.csv"
OUTPUTS_DIR="${SUBMISSION_PARENT_DIR}/outputs"
ANALYSIS_DIR="${SUBMISSION_PARENT_DIR}/analysis"

test -d "${VENV_BIN}"
test -f "${METADATA_CSV}"
test -d "${SUBMISSION_PARENT_DIR}/submission"

cd "$SUBMISSION_PARENT_DIR"
mkdir -p logs

# Empty and recreate local outputs and analysis directories
rm -rf "$OUTPUTS_DIR" "$ANALYSIS_DIR"
mkdir -p "$OUTPUTS_DIR" "$ANALYSIS_DIR"

# Replicate Dockerfile ENV variables on the host
export POLICY="submission.my_policy.MyPolicy"
export OBS_BUILDER="submission.my_observation_builder.MyObservationBuilder"
export PYTHONPATH="${SUBMISSION_PARENT_DIR}:${PYTHONPATH:-}"

# Use the fresh virtual environment directly and match CPU thread counts
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${VENV_BIN}:${PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# Generate trajectories from metadata
"${VENV_BIN}/flatland-trajectory-generate-from-metadata" \
  --metadata-csv "$METADATA_CSV" \
  --data-dir "$OUTPUTS_DIR"

# Run trajectory analysis and print report
"${VENV_BIN}/flatland-trajectory-analysis" \
  --root-data-dir "$OUTPUTS_DIR" \
  --output-dir "$ANALYSIS_DIR"

ls -al "$ANALYSIS_DIR"
cat "${ANALYSIS_DIR}/all_trains_arrived.csv"
