#!/bin/bash
#SBATCH --job-name=ds492-sipp-gat
#SBATCH --account=phan
#SBATCH --partition=general
#SBATCH --qos=standard
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=benchmarks/ecml2026/logs/sipp-gat-%j.log
#SBATCH --error=benchmarks/ecml2026/logs/sipp-gat-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
.venv-ecml/bin/python -u -m gat.evaluate_sipp --split development --workers 4 --output "benchmarks/ecml2026/runs/sipp_three_smoke_${SLURM_JOB_ID}"
.venv-ecml/bin/python -u -m gat.evaluate_sipp --split test --workers 4 --output "benchmarks/ecml2026/runs/sipp_three_test_${SLURM_JOB_ID}"
