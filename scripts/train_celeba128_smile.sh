#!/bin/bash
#SBATCH --job-name=pmf_celeba128_smile_ft
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --time=36:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${PROJECT_ROOT}"

module load LUMI/25.03
module load cray-python

export PYTHONUNBUFFERED=1
export PYTHONPATH=$(pwd):$(pwd)/src:$PYTHONPATH
# Keep the same effective global batch as before when scaling to 8 GPUs:
# micro_batch_size=32 in config, WORLD_SIZE=8 here, so train.py auto-sets
# gradient_accumulation_steps to 1 and preserves global_batch_size=256.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export SLURM_CPU_BIND=none

export WORLD_SIZE=${SLURM_NTASKS:-1}
export MASTER_ADDR=${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)}
export MASTER_PORT=${MASTER_PORT:-$((10000 + SLURM_JOB_ID % 50000))}

export WANDB_PROJECT="${WANDB_PROJECT:-FiRe}"

mkdir -p outputs/celeba128_smile/logs

CONFIG="${CONFIG:-configs/pMF-CelebA128-smile.yaml}"
RESUME_CKPT="${RESUME_CKPT:-}"

echo "=========================================="
echo "Fine-tuning pMF - CelebA Smile 128x128"
echo "Config: ${CONFIG}"
if [ -n "${RESUME_CKPT}" ]; then
    echo "Resume from: ${RESUME_CKPT}"
else
    echo "Training from scratch (resume checkpoint empty)"
fi
echo "=========================================="

if [ -n "${RESUME_CKPT}" ]; then
    srun --cpu-bind=none --gpu-bind=closest --exact --ntasks="${SLURM_NTASKS:-8}" --ntasks-per-node="${SLURM_NTASKS_PER_NODE:-8}" --gpus-per-task=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
        /usr/bin/bash -lc 'export RANK=${SLURM_PROCID}; export LOCAL_RANK=${SLURM_LOCALID}; python scripts/train.py --config "'"${CONFIG}"'" --resume "'"${RESUME_CKPT}"'"'
else
    srun --cpu-bind=none --gpu-bind=closest --exact --ntasks="${SLURM_NTASKS:-8}" --ntasks-per-node="${SLURM_NTASKS_PER_NODE:-8}" --gpus-per-task=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
        /usr/bin/bash -lc 'export RANK=${SLURM_PROCID}; export LOCAL_RANK=${SLURM_LOCALID}; python scripts/train.py --config "'"${CONFIG}"'"'
fi

echo "=========================================="
echo "Done. Checkpoints: .../celeba128_smile/checkpoints/"
echo "=========================================="
