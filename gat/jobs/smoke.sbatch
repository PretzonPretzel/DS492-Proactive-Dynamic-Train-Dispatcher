#!/bin/bash
#SBATCH --job-name=ds492-gat-smoke
#SBATCH --account=phan
#SBATCH --partition=debug_gpu
#SBATCH --qos=debug
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=benchmarks/ecml2026/logs/smoke-%j.log
#SBATCH --error=benchmarks/ecml2026/logs/smoke-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
.venv-ecml/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print("GPU:", torch.cuda.get_device_name(0), flush=True)'
.venv-ecml/bin/python -m unittest discover -s tests -p 'test_gat_ppo.py' -v
.venv-ecml/bin/python -u gat/main.py --device cuda --workers 4 --episodes 16 --batch-episodes 16 --validation-interval 16 --unseen-seed 49000 --output "benchmarks/ecml2026/runs/smoke_${SLURM_JOB_ID}"
