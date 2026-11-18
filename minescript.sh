#!/bin/bash -l
#SBATCH --job-name=minescript
#SBATCH --output=%x.%j.out # %x.%j expands to slurm JobName.JobID
#SBATCH --error=%x.%j.out # prints the error message
#SBATCH --partition=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=4G
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-492-mx6-ds2296
#SBATCH --time=01:00:00  # D-HH:MM:SS

set -e

module purge
module load wulver
module load easybuild
module load GCCcore/13.3.0
module load Python/3.12.3
module load uv
uv sync
uv venv
source .venv/bin/activate

python ./notebooks/Collection.py
