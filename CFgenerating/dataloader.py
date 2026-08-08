from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image

from CFgenerating.mask_utils import mask_to_rgb


_IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}


@dataclass(frozen=True)
class CounterfactualRecord:
    path: Path
    source_name: str
    target_name: str
    source_idx: int
    target_idx: int


def _build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def _list_class_dirs(root: Path) -> list[Path]:
    class_dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    if len(class_dirs) != 2:
        raise ValueError(
            f'Experiment 1A expects exactly 2 class folders under {root}, '
            f'but found {len(class_dirs)}: {[p.name for p in class_dirs]}'
        )
    return class_dirs


def _list_images(class_dir: Path) -> list[Path]:
    return sorted([p for p in class_dir.rglob('*') if p.is_file() and p.suffix.lower() in _IMG_EXTS])


class BinaryCounterfactualDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        image_size: int,
        max_images_per_class: int | None = None,
        seed: int = 42,
        num_shards: int = 1,
        shard_index: int = 0,
    ) -> None:
        self.root = Path(image_dir).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f'Image directory not found: {self.root}')
        if not self.root.is_dir():
            raise NotADirectoryError(f'Expected a directory: {self.root}')

        class_dirs = _list_class_dirs(self.root)
        self.class_names = [p.name for p in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.transform = _build_transform(image_size)

        if num_shards < 1:
            raise ValueError(f'num_shards must be >= 1, got {num_shards}')
        if not (0 <= shard_index < num_shards):
            raise ValueError(f'shard_index must be in [0, {num_shards}), got {shard_index}')

        rng = random.Random(seed)
        self.records: list[CounterfactualRecord] = []

        for source_idx, class_dir in enumerate(class_dirs):
            image_paths = _list_images(class_dir)
            if not image_paths:
                raise ValueError(f'No images found under class folder: {class_dir}')

            if max_images_per_class is not None and len(image_paths) > max_images_per_class:
                image_paths = sorted(rng.sample(image_paths, max_images_per_class))

            if num_shards > 1:
                image_paths = image_paths[shard_index::num_shards]

            target_idx = 1 - source_idx
            source_name = self.class_names[source_idx]
            target_name = self.class_names[target_idx]
            for image_path in image_paths:
                self.records.append(
                    CounterfactualRecord(
                        path=image_path,
                        source_name=source_name,
                        target_name=target_name,
                        source_idx=source_idx,
                        target_idx=target_idx,
                    )
                )

        if not self.records:
            raise ValueError(f'No usable images found under: {self.root}')

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        image = Image.open(record.path).convert('RGB')
        image_tensor = self.transform(image)

        return {
            'image': image_tensor,
            'path': str(record.path),
            'filename': record.path.name,
            'stem': record.path.stem,
            'source_name': record.source_name,
            'target_name': record.target_name,
            'source_idx': torch.tensor(record.source_idx, dtype=torch.long),
            'target_idx': torch.tensor(record.target_idx, dtype=torch.long),
        }


def build_counterfactual_loader(
    image_dir: str,
    image_size: int,
    batch_size: int = 4,
    num_workers: int = 0,
    max_images_per_class: int | None = None,
    seed: int = 42,
    num_shards: int = 1,
    shard_index: int = 0,
) -> DataLoader:
    dataset = BinaryCounterfactualDataset(
        image_dir=image_dir,
        image_size=image_size,
        max_images_per_class=max_images_per_class,
        seed=seed,
        num_shards=num_shards,
        shard_index=shard_index,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def to_display_range(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)


def _caption_x_view_with_target_prob(x_pmf: torch.Tensor, target_prob: float) -> torch.Tensor:
    """Overlay p(tgt) on top of x_view for step panels. x_pmf: 3xHxW in [-1,1] or [0,1]."""
    x = to_display_range(x_pmf) if float(x_pmf.min().item()) < -0.01 else x_pmf.clamp(0.0, 1.0)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode='RGB')
    draw = ImageDraw.Draw(pil)
    text = f'p(tgt)={float(target_prob):.4f}'
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
        draw.text((4 + dx, 4 + dy), text, fill=(0, 0, 0))
    draw.text((4, 4), text, fill=(255, 255, 255))
    out = np.asarray(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(out).permute(2, 0, 1)


def build_panel(
    x_orig: torch.Tensor,
    heatmap_rgb: torch.Tensor,
    mask_rgb: torch.Tensor,
    x_cf: torch.Tensor,
) -> torch.Tensor:
    return torch.cat(
        [
            to_display_range(x_orig),
            heatmap_rgb.clamp(0.0, 1.0),
            mask_rgb.clamp(0.0, 1.0),
            to_display_range(x_cf),
        ],
        dim=2,
    )


def build_debug_step_panel(
    x_view_curr: torch.Tensor,
    target_prob: float,
    heatmap_rgb: torch.Tensor,
    mask_rgb: torch.Tensor,
    x_view_next: torch.Tensor,
    mask_union_rgb: torch.Tensor | None = None,
) -> torch.Tensor:
    """One row panel for a single inner step.

    Columns (left-to-right):
        x_view (with p(tgt) caption) | heatmap | mask_soft (this step)
        [| mask_hard_union (running union for z)] | next-step x_view preview.
    """
    x0 = _caption_x_view_with_target_prob(x_view_curr, target_prob)
    cols = [x0, heatmap_rgb.clamp(0.0, 1.0), mask_rgb.clamp(0.0, 1.0)]
    if mask_union_rgb is not None:
        cols.append(mask_union_rgb.clamp(0.0, 1.0))
    cols.append(to_display_range(x_view_next))
    return torch.cat(cols, dim=2)


def _save_debug_step_images(
    debug_dir: Path,
    step_info: dict[str, Any],
) -> None:
    step_dir = debug_dir / f"step_{int(step_info['step']):02d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    save_image(
        to_display_range(step_info['x_view_curr']),
        step_dir / 'x_view_curr.png',
    )
    save_image(
        mask_to_rgb(step_info['mask_soft']).clamp(0.0, 1.0),
        step_dir / 'mask_soft.png',
    )

    union_tensor = step_info.get('mask_hard_union', None)
    if union_tensor is not None:
        save_image(
            mask_to_rgb(union_tensor).clamp(0.0, 1.0),
            step_dir / 'mask_hard_union.png',
        )

    x_view_next = step_info.get('x_view_next', step_info['x_view_curr'])
    save_image(
        to_display_range(x_view_next),
        step_dir / 'x_view_next.png',
    )


def save_outputs(
    output_dir: Path,
    batch: dict[str, Any],
    x_cf: torch.Tensor,
    final_mask_bundle: dict[str, torch.Tensor],
    t0: float,
    orig_target_prob: torch.Tensor,
    cf_target_prob: torch.Tensor,
    metrics: dict[str, torch.Tensor],
    csv_writer,
    debug_steps_batch=None,
) -> dict[str, float]:
    total_cf_save_seconds = 0.0
    total_saved = 0

    batch_size = int(x_cf.shape[0])
    for idx in range(batch_size):
        source_name = batch['source_name'][idx]
        target_name = batch['target_name'][idx]
        stem = batch['stem'][idx]
        pair_dir = output_dir / f't_{t0:.2f}' / f'{source_name}_to_{target_name}'
        sample_dir = pair_dir / stem
        sample_dir.mkdir(parents=True, exist_ok=True)

        orig_path = sample_dir / 'orig.png'
        cf_path = sample_dir / 'cf.png'
        panel_path = sample_dir / 'panel.png'
        x_cf_cpu = x_cf[idx].detach().cpu()
        x_orig_cpu = batch['image'][idx].detach().cpu()
        heatmap_rgb_cpu = final_mask_bundle['heatmap_rgb'][idx].detach().cpu()
        mask_rgb_cpu = mask_to_rgb(final_mask_bundle['mask_soft'][idx, 0].detach().cpu())
        cf_save_start = time.perf_counter()
        save_image(to_display_range(x_cf_cpu), cf_path)
        cf_save_seconds = time.perf_counter() - cf_save_start
        total_cf_save_seconds += cf_save_seconds
        total_saved += 1

        save_image(to_display_range(x_orig_cpu), orig_path)
        final_panel = build_panel(
            x_orig_cpu,
            heatmap_rgb_cpu,
            mask_rgb_cpu,
            x_cf_cpu,
        )
        save_image(final_panel, panel_path)

        if debug_steps_batch is not None:
            debug_dir = sample_dir / 'debug_steps'
            debug_dir.mkdir(parents=True, exist_ok=True)
            for step_info in debug_steps_batch[idx]:
                _save_debug_step_images(debug_dir, step_info)

        csv_writer.writerow({
            'input_path': batch['path'][idx],
            'source_name': source_name,
            'target_name': target_name,
            'source_idx': int(batch['source_idx'][idx].item()),
            'target_idx': int(batch['target_idx'][idx].item()),
            'noise_level': f'{t0:.4f}',
            'orig_target_prob': f"{float(orig_target_prob[idx].item()):.6f}",
            'cf_target_prob': f"{float(cf_target_prob[idx].item()):.6f}",
            'joint_target_prob': f"{float(metrics['target_prob'][idx].item()):.6f}",
            'joint_loss': f"{float(metrics['joint_loss'][idx].item()):.6f}",
            'cls_loss': f"{float(metrics['cls_loss'][idx].item()):.6f}",
            'perc_loss': f"{float(metrics['perc_loss'][idx].item()):.6f}",
            'tv_loss': f"{float(metrics['tv_loss'][idx].item()):.6f}",
            'grad_norm': f"{float(metrics['grad_norm'][idx].item()):.6f}",
            'used_inner_steps': int(metrics['used_inner_steps'][idx].item()),
            'stopped_early': int(bool(metrics['stopped_early'][idx].item())),
            'orig_path': str(orig_path),
            'cf_path': str(cf_path),
            'panel_path': str(panel_path),
        })

    return {
        'num_saved': float(total_saved),
        'total_cf_save_seconds': float(total_cf_save_seconds),
    }


__all__ = [
    'BinaryCounterfactualDataset',
    'build_counterfactual_loader',
    'build_panel',
    'save_outputs',
    'to_display_range',
]
