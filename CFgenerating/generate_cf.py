from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from tqdm import tqdm


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / 'src'
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from CFgenerating.core import VGGFeaturePerceptualLoss, classifier_target_prob, joint_guided_decode, load_pmf_model
from CFgenerating.dataloader import build_counterfactual_loader, save_outputs
from CFgenerating.mask_utils import get_classifier_bundle, make_mask_bundle_batch_from_pmf_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Joint classifier+pMF counterfactual generation. The mask is built once per image as topk -> LCC -> dilate -> feather; mask_hard drives latent reset (with running union across steps), mask_soft drives x_view compositing. Step size can be a fixed --guidance_scale or a single global --adaptive_guidance schedule.'
    )
    parser.add_argument('--config', required=True, help='Path to the pMF YAML config.')
    parser.add_argument('--checkpoint', required=True, help='Path to the trained pMF checkpoint.')
    parser.add_argument(
        '--classifier_checkpoint',
        required=True,
        help='Classifier checkpoint used for mask generation and classifier guidance.',
    )
    parser.add_argument(
        '--classifier_query_label',
        type=int,
        default=31,
        help='Attribute index for classifier guidance. CelebA uses the 40-label convention; CelebA-HQ official classifier supports 20 (Male), 31 (Smile), and 39 (Young).',
    )
    parser.add_argument(
        '--classifier_mode',
        choices=['auto', 'legacy_celeba', 'celebahq'],
        default='auto',
        help='Classifier loading mode. Use celebahq for the CelebAMask-HQ official checkpoint.tar; keep auto for the legacy CelebA classifier.',
    )
    parser.add_argument(
        '--image_dir',
        required=True,
        help='Directory with exactly two class folders, e.g. .../val/non-smile and .../val/smile.',
    )
    parser.add_argument('--output_dir', required=True, help='Directory to save generated panels and metadata.')
    parser.add_argument(
        '--noise_levels',
        type=float,
        nargs='+',
        default=[0.8],
        help='Noise strengths t0. Each image uses the same epsilon across all listed values.',
    )
    parser.add_argument('--solver_steps', type=int, default=1, help='Number of pMF denoising steps from t0 to 0.')
    parser.add_argument('--schedule', choices=['linear', 'cosine'], default='linear')
    parser.add_argument(
        '--guidance_inner_steps',
        type=int,
        default=10,
        help='How many same-timestep refinements to run before the final decode.',
    )
    parser.add_argument('--early_stop_on_flip', action='store_true', help='Stop refining a sample once target prob exceeds the threshold.')
    parser.add_argument('--early_stop_target_prob', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--num_shards', type=int, default=1, help='Split the dataset into this many deterministic shards for multi-GPU generation.')
    parser.add_argument('--shard_index', type=int, default=0, help='Which shard to process, in [0, num_shards).')
    parser.add_argument('--max_images_per_class', type=int, default=None)
    parser.add_argument('--cfg_scale', type=float, default=1.0)
    parser.add_argument('--guidance_scale', type=float, default=0.02, help='Fixed step size used when --adaptive_guidance is OFF; also the base scale used when --adaptive_guidance is ON.')
    parser.add_argument('--adaptive_guidance', action='store_true', help='Use a single global adaptive step size: warm-up at step 0, then base * (step/total) * max(0, (threshold - p_tgt)/threshold).')
    parser.add_argument('--grad_normalize', choices=['mean_abs', 'l2', 'none'], default='mean_abs')
    parser.add_argument('--lambda_cls', type=float, default=1.0)
    parser.add_argument('--lambda_perc', type=float, default=0.5)
    parser.add_argument('--lambda_tv', type=float, default=0.01)
    parser.add_argument('--perc_layer', type=int, default=18, help='VGG feature depth for the MaskDiME-style perceptual loss.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mask_topk_percent', type=float, default=5.0, help='Top-k%% of the heatmap to keep as the binary editing core (before LCC/dilate/feather).')
    parser.add_argument('--mask_dilate_radius', type=int, default=2, help='Morphological dilation radius (pixels) applied to the LCC-cleaned top-k core. Defines mask_hard used for z reset and the outer boundary for feathering.')
    parser.add_argument('--mask_feather_width', type=int, default=3, help='Feather width (pixels) across the (dilated \\ core) ring used to build mask_soft for x_view compositing.')
    parser.add_argument('--dynamic_mask', action='store_true', help='Recompute a fresh mask from the current x_view after each inner step.')
    parser.add_argument(
        '--save_debug_steps',
        action='store_true',
        help='Save per-inner-step debug folders. Each step gets its own directory with x_view_curr, mask_soft, mask_hard_union, and x_view_next images.',
    )
    parser.add_argument('--mask_attribution_method', choices=['ig', 'grad'], default='grad')
    parser.add_argument('--ig_steps', type=int, default=100)
    parser.add_argument('--ig_batch_size', type=int, default=16)
    parser.add_argument('--n_smooth', type=int, default=20)
    parser.add_argument('--noise_level', type=float, default=0.10)
    parser.add_argument('--baseline', choices=['blur', 'black'], default='blur')
    parser.add_argument('--blur_sigma', type=float, default=10.0)
    parser.add_argument('--smooth_sigma', type=float, default=3.0)
    parser.add_argument('--mask_objective', choices=['source_only', 'target_only', 'target_minus_source', 'source_minus_target'], default='target_only', help='Attribution objective used to build the editing mask.')
    parser.add_argument('--device', default='auto', help='Device string, e.g. cuda, cuda:0, cpu. Default: auto.')
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_arg)


def validate_noise_levels(noise_levels: list[float]) -> list[float]:
    cleaned = []
    for level in noise_levels:
        level = float(level)
        if not (0.0 < level <= 1.0):
            raise ValueError(f'Each noise level must be in (0, 1], but got {level}')
        cleaned.append(level)
    return cleaned


def main() -> None:
    args = parse_args()
    args.noise_levels = validate_noise_levels(args.noise_levels)
    if args.solver_steps < 1:
        raise ValueError('--solver_steps must be >= 1')
    if args.guidance_inner_steps < 1:
        raise ValueError('--guidance_inner_steps must be >= 1')
    if not (0.0 < args.mask_topk_percent <= 100.0):
        raise ValueError('--mask_topk_percent must be in (0, 100]')
    if args.mask_dilate_radius < 0:
        raise ValueError('--mask_dilate_radius must be >= 0')
    if args.mask_feather_width < 0:
        raise ValueError('--mask_feather_width must be >= 0')
    if not (0.0 <= args.early_stop_target_prob <= 1.0):
        raise ValueError('--early_stop_target_prob must be in [0, 1]')
    if args.num_shards < 1:
        raise ValueError('--num_shards must be >= 1')
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError('--shard_index must be in [0, num_shards)')

    set_seed(args.seed)
    device = resolve_device(args.device)

    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pmf_model, config = load_pmf_model(args.config, args.checkpoint, device=device)
    classifier_bundle = get_classifier_bundle(
        args.classifier_checkpoint,
        device,
        query_label=args.classifier_query_label,
        classifier_mode=args.classifier_mode,
    )

    perceptual_model = None
    if args.lambda_perc > 0.0:
        perceptual_model = VGGFeaturePerceptualLoss(layer=args.perc_layer).to(device).eval()

    loader = build_counterfactual_loader(
        image_dir=args.image_dir,
        image_size=config.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_images_per_class=args.max_images_per_class,
        seed=args.seed,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )

    if args.num_shards > 1:
        metadata_path = output_dir / f'metadata_shard{args.shard_index:02d}.csv'
    else:
        metadata_path = output_dir / 'metadata.csv'

    total_cf_core_seconds = 0.0
    total_cf_save_seconds = 0.0
    total_saved = 0
    wall_start = time.perf_counter()

    with metadata_path.open('w', newline='', encoding='utf-8') as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                'input_path',
                'source_name',
                'target_name',
                'source_idx',
                'target_idx',
                'noise_level',
                'orig_target_prob',
                'cf_target_prob',
                'joint_target_prob',
                'joint_loss',
                'cls_loss',
                'perc_loss',
                'tv_loss',
                'grad_norm',
                'used_inner_steps',
                'stopped_early',
                'orig_path',
                'cf_path',
                'panel_path',
            ],
        )
        writer.writeheader()

        for batch in tqdm(loader, desc='Generating joint-guided counterfactual panels'):
            x_orig = batch['image'].to(device)
            y_source = batch['source_idx'].to(device)
            y_target = batch['target_idx'].to(device)
            eps = torch.randn_like(x_orig)

            init_mask_bundle = make_mask_bundle_batch_from_pmf_batch(
                x_pmf_batch=x_orig,
                source_idx_batch=y_source,
                target_idx_batch=y_target,
                classifier_bundle=classifier_bundle,
                device=device,
                args=args,
            )
            orig_target_prob = classifier_target_prob(classifier_bundle, x_orig, y_target)

            for t0 in args.noise_levels:
                cf_core_start = time.perf_counter()
                _z_t, x_cf, final_mask_bundle, metrics, debug_steps_batch = joint_guided_decode(
                    pmf_model=pmf_model,
                    perceptual_model=perceptual_model,
                    classifier_bundle=classifier_bundle,
                    x_orig=x_orig,
                    y_source=y_source,
                    y_target=y_target,
                    mask_bundle=init_mask_bundle,
                    t0=t0,
                    eps=eps,
                    args=args,
                )
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                total_cf_core_seconds += time.perf_counter() - cf_core_start

                cf_target_prob = classifier_target_prob(classifier_bundle, x_cf, y_target)
                save_stats = save_outputs(
                    output_dir=output_dir,
                    batch=batch,
                    x_cf=x_cf,
                    final_mask_bundle=final_mask_bundle,
                    t0=t0,
                    orig_target_prob=orig_target_prob,
                    cf_target_prob=cf_target_prob,
                    metrics=metrics,
                    csv_writer=writer,
                    debug_steps_batch=debug_steps_batch,
                )
                total_cf_save_seconds += float(save_stats.get('total_cf_save_seconds', 0.0))
                total_saved += int(save_stats.get('num_saved', 0))
                csv_file.flush()

    wall_seconds = time.perf_counter() - wall_start
    print(f'Done. Outputs saved under: {output_dir}')
    if args.num_shards > 1:
        print(f'Shard {args.shard_index}/{args.num_shards} metadata CSV: {metadata_path}')
    else:
        print(f'Metadata CSV: {metadata_path}')
    print(
        f'Timing: wall={wall_seconds:.2f}s | cf_core={total_cf_core_seconds:.2f}s '
        f'| cf_save={total_cf_save_seconds:.2f}s | saved={total_saved} '
        f'| throughput={(total_saved / wall_seconds if wall_seconds > 0 else 0.0):.3f} samples/s'
    )


if __name__ == '__main__':
    main()
