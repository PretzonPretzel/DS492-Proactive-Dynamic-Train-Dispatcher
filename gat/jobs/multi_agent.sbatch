#!/bin/bash
#SBATCH --job-name=ds492-multi-ppo
#SBATCH --account=phan
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --output=benchmarks/ecml2026/logs/multi-agent-%j.log
#SBATCH --error=benchmarks/ecml2026/logs/multi-agent-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
.venv-ecml/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print("GPU:", torch.cuda.get_device_name(0), flush=True)'
.venv-ecml/bin/python -u gat/main.py --multi-agent --device cuda --workers 8 --episodes 512 --batch-episodes 64 --validation-interval 128 --seed 0 --unseen-seed 50000 --output "benchmarks/ecml2026/runs/multi_agent_${SLURM_JOB_ID}"
