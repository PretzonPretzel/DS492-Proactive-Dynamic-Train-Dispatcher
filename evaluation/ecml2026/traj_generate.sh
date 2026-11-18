#!/bin/bash -l
#SBATCH --job-name=ecml26_traj_gen
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.out
#SBATCH --partition=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-492-mx6-ds2296
#SBATCH --time=00:20:00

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

# Required by flatland-trajectory-generate-from-policy (from evaluation/ecml2026/Dockerfile)
export POLICY="submission.my_policy.MyPolicy"
export OBS_BUILDER="submission.my_observation_builder.MyObservationBuilder"
export PYTHONPATH="$SLURM_SUBMIT_DIR"

source ../../.venv/bin/activate
mkdir -p outputs

flatland-trajectory-generate-from-policy \
  --data-dir outputs \
  --rewards flatland.envs.rewards.ECML2026Rewards \
  --env-path reinforcement_learning/sampling/level_0_scenario_1.pkl

# Verify trajectory outputs (matching CI workflow)
test -s outputs/event_logs/ActionEvents.discrete_action.tsv
test -s outputs/event_logs/TrainMovementEvents.trains_arrived.tsv
echo "Trajectory generation and verification succeeded!"
