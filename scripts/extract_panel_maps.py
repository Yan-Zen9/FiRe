"""Extract the exact saliency map and editing mask from a run's saved panel.png.

`CFgenerating/dataloader.py:build_panel` concatenates four 256-wide tiles along
the width axis with no padding:

    [ x_orig | heatmap_rgb | mask_soft | x_cf ]

Tile 1 and tile 2 are the *final* `mask_bundle` entries actually used to composite
the counterfactual, so extracting them is exact — unlike recomputing the mask from
the original image, which cannot reproduce `--dynamic_mask` drift (the mask is
recomputed every inner step and the composite uses the last one) nor the SmoothGrad
seed. Verified on 4 samples: IoU 0.999 against support(|orig - cf|).

Since the final image is `mask_soft * x_hat + (1 - mask_soft) * x_orig`, pixels
outside the mask are bit-identical to the input, so support(|orig - cf|) IS the
mask. That identity is what makes this check meaningful.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract exact saliency/mask from a run panel.png")
    p.add_argument("--sample-dir", required=True,
                   help="Run sample directory containing orig.png, cf.png and panel.png.")
    p.add_argument("--outdir", required=True)
    p.add_argument("--prefix", default="", help="Filename prefix, e.g. 'x_1_'.")
    p.add_argument("--copy-pair", action="store_true",
                   help="Also copy orig.png/cf.png as <prefix>orig.png/<prefix>cf.png.")
    return p.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def make_diff_map(orig: np.ndarray, cf: np.ndarray) -> np.ndarray:
    """MaskDiME-style: per-pixel L1 summed over RGB, normalised, JET."""
    diff = np.abs(orig.astype(np.float32) - cf.astype(np.float32)).sum(axis=2)
    if diff.max() > 0:
        diff = 255.0 * diff / diff.max()
    jet_bgr = cv2.applyColorMap(diff.astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    args = parse_args()
    sample_dir = Path(args.sample_dir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix

    orig = load_rgb(sample_dir / "orig.png")
    cf = load_rgb(sample_dir / "cf.png")
    panel = load_rgb(sample_dir / "panel.png")

    height, width = panel.shape[:2]
    if width != 4 * height:
        raise ValueError(f"Expected a 4-tile panel of {height}x{4 * height}, got {height}x{width}")

    saliency = panel[:, height:2 * height]
    # mask_soft was written through mask_to_rgb, so all three channels are equal.
    mask_soft = panel[:, 2 * height:3 * height, 0]
    # mask_soft is 1 inside the core and ramps to 0 across the feather ring, so its
    # support is exactly mask_hard.
    mask_hard = ((mask_soft > 0).astype(np.uint8)) * 255

    outputs = {
        f"{prefix}saliency_map.png": saliency,
        f"{prefix}mask_binary.png": mask_hard,
        f"{prefix}mask_soft.png": mask_soft,
        f"{prefix}diff_map.png": make_diff_map(orig, cf),
    }
    if args.copy_pair:
        outputs[f"{prefix}orig.png"] = orig
        outputs[f"{prefix}cf.png"] = cf

    for name, arr in outputs.items():
        Image.fromarray(arr).save(outdir / name)
        print(f"Saved → {outdir / name}")

    support = np.abs(orig.astype(np.float32) - cf.astype(np.float32)).sum(axis=2) > 0
    hard = mask_hard > 127
    iou = (hard & support).sum() / max((hard | support).sum(), 1)
    print(f"mask {100 * hard.mean():.2f}%  diff support {100 * support.mean():.2f}%  IoU {iou:.4f}")


if __name__ == "__main__":
    main()
