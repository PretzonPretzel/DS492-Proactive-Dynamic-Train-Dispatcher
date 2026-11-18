#!/bin/bash -l
#SBATCH --job-name=ecml26_sipp_full
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.out
#SBATCH --partition=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-492-mx6-ds2296
#SBATCH --time=01:00:00

set -e

module purge
module load wulver
module load easybuild
module load GCCcore/13.3.0
module load Python/3.12.3

cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

export POLICY="submission.my_policy.MyPolicy"
export OBS_BUILDER="submission.my_observation_builder.MyObservationBuilder"
export PYTHONPATH="$SLURM_SUBMIT_DIR"

source ../../.venv/bin/activate
mkdir -p dev/results

python -m dev.evaluate \
  --glob "reinforcement_learning/curriculum/curriculum/example_curriculum/*.pkl" \
  --jobs "$SLURM_CPUS_PER_TASK" \
  --out dev/results/sipp_full.csv
