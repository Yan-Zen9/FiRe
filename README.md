# FiRe: Fixed-Noise Refinement for Visual Counterfactual Explanations

Official PyTorch implementation of **FiRe: Fixed-Noise Refinement for Visual Counterfactual Explanations**, accepted at **BMVC 2026**.

[**Project Page**](https://yan-zen9.github.io/FiRe/) · [**Code**](https://github.com/Yan-Zen9/FiRe) · **arXiv coming soon**

FiRe generates localized visual counterfactual explanations by refining a fixed noisy state with classifier guidance and dynamically updated attribution masks. The implementation supports CelebA and CelebA-HQ experiments for age and smile attributes.

> **Release status.** The source code and experiment configurations are available. Paper, pretrained checkpoints, and the final BibTeX entry will be added when they are ready for public release.

## Repository structure

```text
FiRe/
├── CFgenerating/       # Counterfactual generation and mask refinement
├── configs/            # CelebA and CelebA-HQ experiment configurations
├── scripts/            # Training, evaluation, generation, and visualization tools
├── src/pmf/            # Pixel Mean Flow backbone and optimization code
├── pyproject.toml
└── requirements.txt
```

## Installation

Python 3.10 or newer is recommended. Install the PyTorch build appropriate for your CUDA or ROCm platform if the pinned build in `requirements.txt` is not suitable.

```bash
git clone git@github.com:Yan-Zen9/FiRe.git
cd FiRe

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Data preparation

Training data should use one directory per class. Counterfactual generation currently expects exactly two class directories:

```text
data/celeba/age/
├── train/
│   ├── old/
│   └── young/
└── val/
    ├── old/
    └── young/
```

For smile experiments, use analogous `non-smile/` and `smile/` directories. Update the `paths.data_path` entry in the selected YAML configuration when using another location.

## Training

The repository provides configurations for four settings:

- CelebA 128 × 128: age and smile
- CelebA-HQ 256 × 256: age and smile

Single-process training:

```bash
python scripts/train.py --config configs/pMF-CelebA128-age.yaml
```

Distributed training with eight GPUs:

```bash
torchrun --standalone --nproc_per_node=8 \
  scripts/train.py --config configs/pMF-CelebA128-age.yaml
```

To resume training, add `--resume /path/to/checkpoint.pt`. The shell scripts in `scripts/` are SLURM examples and can be configured through environment variables for a particular cluster.

## Counterfactual generation

The input directory must contain two class folders. A minimal CelebA age example is:

```bash
python CFgenerating/generate_cf.py \
  --config configs/pMF-CelebA128-age.yaml \
  --checkpoint checkpoints/fire_celeba128_age.pt \
  --classifier_checkpoint checkpoints/celeba_classifier.pth \
  --classifier_query_label 39 \
  --image_dir data/celeba/age/val \
  --output_dir outputs/counterfactuals/celeba_age \
  --noise_levels 0.4 \
  --solver_steps 1 \
  --guidance_inner_steps 15 \
  --early_stop_on_flip \
  --early_stop_target_prob 0.85 \
  --guidance_scale 0.02 \
  --adaptive_guidance \
  --lambda_cls 1.0 \
  --lambda_perc 0.20 \
  --lambda_tv 0.01 \
  --mask_attribution_method grad \
  --mask_objective target_only \
  --mask_topk_percent 8 \
  --mask_dilate_radius 2 \
  --mask_feather_width 3 \
  --dynamic_mask
```

Generated samples, panels, masks, and metadata are written beneath `--output_dir`.

## Unconditional evaluation

```bash
python scripts/eval.py \
  --config configs/pMF-CelebA128-age.yaml \
  --checkpoint checkpoints/fire_celeba128_age.pt \
  --output_dir outputs/evaluation \
  --num_samples 100 \
  --batch_size 16 \
  --num_steps 1
```

Run `python scripts/eval.py --help` for multi-checkpoint evaluation and FID options.

## Checkpoints and paper

Pretrained checkpoints and the paper link will be posted here. Large checkpoints are intentionally excluded from Git and should be distributed through a release or model-hosting service.

## Citation

Please cite the BMVC 2026 paper. The final BibTeX entry will be added after the proceedings metadata is available.

## Acknowledgements

This implementation builds on the Pixel Mean Flow (pMF) codebase and its one-step, latent-free image-generation formulation. We thank the pMF authors and the developers of the open-source libraries used in this project.

## License

License information will be added after the release terms for the project and its upstream components have been confirmed.
