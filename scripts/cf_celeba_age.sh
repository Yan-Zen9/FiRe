#!/bin/bash
#SBATCH --job-name=cf_celeba_age_adaptive
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=05:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${PROJECT_ROOT}"

module load LUMI/25.03
module load cray-python

PYTHON_BIN="${PYTHON_BIN:-python}"

export PYTHONUNBUFFERED=1
export PYTHONPATH=$(pwd):$(pwd)/src:$PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export SLURM_CPU_BIND=none
export NUM_SHARDS=${SLURM_NTASKS:-1}

CONFIG="${CONFIG:-configs/pMF-CelebA128-age.yaml}"
PMF_CKPT="${PMF_CKPT:-checkpoints/fire_celeba128_age.pt}"
CLS_CKPT="${CLS_CKPT:-checkpoints/celeba_classifier.pth}"
IMAGE_DIR="${IMAGE_DIR:-data/celeba/age/val}"
RUN_VERSION="${RUN_VERSION:-version_0}"
OUTPUT_BASE_DIR="${OUTPUT_BASE_DIR:-outputs/counterfactuals/celeba_age}"
OUTPUT_DIR="${OUTPUT_BASE_DIR}/${RUN_VERSION}"
export OUTPUT_DIR

RUN_START_EPOCH=$(date +%s)
RUN_START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S %Z')

mkdir -p "${OUTPUT_BASE_DIR}"
mkdir -p "${OUTPUT_DIR}"
rm -f "${OUTPUT_DIR}/metadata.csv" "${OUTPUT_DIR}"/metadata_shard*.csv

echo "=========================================="
echo "Counterfactual generation - CelebA Age val (old <-> young, single GPU, adaptive guidance, dynamic hard/soft mask: topk=8, dilate=2, feather=3, p=0.85, base g=0.02, perc=0.20)"
echo "Config:      ${CONFIG}"
echo "pMF ckpt:    ${PMF_CKPT}"
echo "Classifier:  ${CLS_CKPT}"
echo "Query label: 39 (Young)"
echo "Image dir:   ${IMAGE_DIR}"
echo "Run version: ${RUN_VERSION}"
echo "Output dir:  ${OUTPUT_DIR}"
echo "Shards:      ${NUM_SHARDS}"
echo "Start time:  ${RUN_START_HUMAN}"
echo "=========================================="

echo "Launching ${NUM_SHARDS} shard task in a single srun step..."
srun --export=ALL,NUM_SHARDS=${NUM_SHARDS} \
  --cpu-bind=none \
  --exact \
  --ntasks=${NUM_SHARDS} \
  --ntasks-per-node=${SLURM_NTASKS_PER_NODE:-1} \
  --gpus-per-task=1 \
  --cpus-per-task=${SLURM_CPUS_PER_TASK:-4} \
  /usr/bin/bash -c '
    SHARD=${SLURM_PROCID}
    echo "[task ${SLURM_PROCID}] starting shard ${SHARD}/${NUM_SHARDS} on $(hostname)"
    "'"${PYTHON_BIN}"'" CFgenerating/generate_cf.py \
      --config "'"${CONFIG}"'" \
      --checkpoint "'"${PMF_CKPT}"'" \
      --classifier_checkpoint "'"${CLS_CKPT}"'" \
      --classifier_query_label 39 \
      --image_dir "'"${IMAGE_DIR}"'" \
      --output_dir "'"${OUTPUT_DIR}"'" \
      --noise_levels 0.4 \
      --solver_steps 1 \
      --guidance_inner_steps 15 \
      --early_stop_on_flip \
      --early_stop_target_prob 0.85 \
      --batch_size 1 \
      --cfg_scale 1.0 \
      --guidance_scale 0.02 \
      --adaptive_guidance \
      --grad_normalize mean_abs \
      --lambda_cls 1.0 \
      --lambda_perc 0.20 \
      --lambda_tv 0.01 \
      --perc_layer 18 \
      --mask_attribution_method grad \
      --mask_objective target_only \
      --mask_topk_percent 8 \
      --mask_dilate_radius 2 \
      --mask_feather_width 3 \
      --dynamic_mask \
      --num_shards ${NUM_SHARDS} \
      --shard_index ${SHARD} \
      --seed $((42 + SHARD))
  '

RUN_END_EPOCH=$(date +%s)
RUN_END_HUMAN=$(date '+%Y-%m-%d %H:%M:%S %Z')
RUN_ELAPSED_SEC=$((RUN_END_EPOCH - RUN_START_EPOCH))

echo "=========================================="
echo "Done. Results: ${OUTPUT_DIR}"
echo "Metadata: ${OUTPUT_DIR}/metadata.csv"
echo "End time:    ${RUN_END_HUMAN}"
echo "Elapsed sec: ${RUN_ELAPSED_SEC}"
echo "=========================================="
