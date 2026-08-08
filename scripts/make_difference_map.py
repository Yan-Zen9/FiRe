"""Minimal MaskDiME-style difference-map and saliency-overlay generator.

Outputs:
  1. saliency_overlay.png  – SmoothGrad heatmap (JET) overlaid on the original image
  2. diff_map.png          – |orig − cf| per-pixel L1, coloured with JET
  3. panel.png             – side-by-side comparison panel (optional)
"""
import argparse
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision import transforms

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from CFgenerating.mask_utils import get_classifier_bundle, make_mask_bundle_from_pmf_tensor


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MaskDiME-style diff map & saliency overlay")
    p.add_argument("--input", required=True, help="Path to the original image.")
    p.add_argument("--counterfactual", required=True, help="Path to the counterfactual image.")
    p.add_argument("--outdir", required=True, help="Output directory.")

    # saliency-related
    p.add_argument("--classifier-checkpoint", default=None)
    p.add_argument("--classifier-query-label", type=int, default=31)
    p.add_argument("--classifier-mode", choices=("auto", "legacy_celeba", "celebahq"), default="auto")
    p.add_argument("--source-idx", type=int, default=None)
    p.add_argument("--target-idx", type=int, default=None)
    p.add_argument("--mask-attribution-method", choices=("grad", "ig"), default="grad")
    p.add_argument("--ig-steps", type=int, default=100)
    p.add_argument("--ig-batch-size", type=int, default=16)
    p.add_argument("--n-smooth", type=int, default=20)
    p.add_argument("--noise-level", type=float, default=0.10)
    p.add_argument("--smooth-sigma", type=float, default=3.0)
    p.add_argument("--mask-objective", default="target_only",
                   choices=("source_only", "target_only", "target_minus_source", "source_minus_target"))
    p.add_argument("--mask-topk-percent", type=float, default=5.0)
    p.add_argument("--mask-dilate-radius", type=int, default=2)
    p.add_argument("--mask-feather-width", type=int, default=3)
    p.add_argument("--saliency-gamma", type=float, default=1.0,
                   help="Gamma correction for the saliency map. >1.0 makes background darker blue, helping light blue/cyan stand out.")
    p.add_argument("--saliency-image-size", type=int, default=None)
    p.add_argument("--saliency-device", default="cpu")

    # overlay controls
    p.add_argument("--overlay-alpha", type=float, default=0.50,
                   help="Blend ratio: 0 = original only, 1 = heatmap only.")
    p.add_argument("--no-panel", action="store_true")
    p.add_argument("--prefix", default="",
                   help="Filename prefix for every output, e.g. 'x_1_' -> x_1_diff_map.png.")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Image I/O
# ──────────────────────────────────────────────────────────────────────────────
def load_rgb_uint8(path: Path) -> np.ndarray:
    """Load image as uint8 HxWx3 RGB array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_pmf_tensor(path: Path, image_size: int) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    with Image.open(path) as img:
        return transform(img.convert("RGB")).unsqueeze(0)


def resize_to_match(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Resize `img` to match the HxW of `ref` (both uint8)."""
    if ref.shape[:2] == img.shape[:2]:
        return img
    h, w = ref.shape[:2]
    return np.asarray(
        Image.fromarray(img).resize((w, h), Image.LANCZOS), dtype=np.uint8
    )


# ──────────────────────────────────────────────────────────────────────────────
# Difference map  (MaskDiME style: simple L1 → JET)
# ──────────────────────────────────────────────────────────────────────────────
def make_diff_map(orig: np.ndarray, cf: np.ndarray) -> np.ndarray:
    """Return a JET-coloured difference map (uint8 HxWx3 RGB).

    Exactly reproduces MaskDiME's ImageSaver logic:
      l0 = |orig - cf|.sum(channel)  →  normalise to [0,255]  →  JET
    """
    diff = np.abs(orig.astype(np.float32) - cf.astype(np.float32))
    diff = diff.sum(axis=2)                          # sum across RGB channels
    if diff.max() > 0:
        diff = 255.0 * diff / diff.max()
    diff_u8 = diff.astype(np.uint8)
    # cv2.applyColorMap returns BGR
    jet_bgr = cv2.applyColorMap(diff_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)


# ──────────────────────────────────────────────────────────────────────────────
# Saliency overlay  (simple alpha-blend of JET heatmap on original)
# ──────────────────────────────────────────────────────────────────────────────
def make_saliency_map(
    saliency_map: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Return a pure JET-coloured saliency heatmap (no original image).

    This matches exactly the heatmap_scalar_to_rgb logic in mask_utils.py
    that is used by generate_cf.py to create the panel.

    Args:
        saliency_map: float32 HxW in [0, 1]
        target_shape: (H, W) to resize to

    Returns:
        uint8 HxWx3 JET image
    """
    h, w = target_shape
    sal_u8 = np.clip(saliency_map * 255.0, 0, 255).astype(np.uint8)
    if sal_u8.shape[:2] != (h, w):
        sal_u8 = np.asarray(
            Image.fromarray(sal_u8, mode="L").resize((w, h), Image.BILINEAR),
            dtype=np.uint8,
        )
    jet_bgr = cv2.applyColorMap(sal_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)


def make_saliency_overlay(
    orig: np.ndarray,
    saliency_rgb: np.ndarray,
    alpha: float = 0.50,
) -> np.ndarray:
    """Blend the JET saliency map with the original image."""
    return cv2.addWeighted(orig, 1.0 - alpha, saliency_rgb, alpha, 0)


# ──────────────────────────────────────────────────────────────────────────────
# Editing mask
# ──────────────────────────────────────────────────────────────────────────────
def mask_to_uint8(mask: torch.Tensor, target_shape: tuple[int, int]) -> np.ndarray:
    """Return the mask as a uint8 HxWx3 grayscale image, resized to target_shape."""
    arr = np.clip(mask.detach().cpu().numpy().astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    h, w = target_shape
    if arr.shape[:2] != (h, w):
        # NEAREST keeps mask_hard strictly binary; mask_soft is already a ramp.
        arr = np.asarray(
            Image.fromarray(arr, mode="L").resize((w, h), Image.NEAREST), dtype=np.uint8
        )
    return np.repeat(arr[:, :, None], 3, axis=2)


def make_mask_overlay(orig: np.ndarray, mask_u8: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Tint the masked region red on top of the original image."""
    tint = np.zeros_like(orig)
    tint[..., 0] = 255
    sel = (mask_u8 > 127)[:, :, None]
    blended = cv2.addWeighted(orig, 1.0 - alpha, tint, alpha, 0)
    return np.where(sel, blended, orig).astype(np.uint8)



# ──────────────────────────────────────────────────────────────────────────────
# Panel (side-by-side stitching)
# ──────────────────────────────────────────────────────────────────────────────
def _load_font(size: int):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/dejavu/DejaVuSerif.ttf",
    ]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def make_panel(images_and_titles, out_path: Path, dpi: int = 300):
    """Stitch a list of (uint8_image, title) pairs into a horizontal panel."""
    h, w = images_and_titles[0][0].shape[:2]
    n = len(images_and_titles)
    font_size = max(16, min(26, w // 10))
    font = _load_font(font_size)
    gap = max(12, w // 20)
    title_band = int(font_size * 2.0)

    canvas_w = 2 * gap + n * w + (n - 1) * gap
    canvas_h = 2 * gap + title_band + h
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    for i, (img, title) in enumerate(images_and_titles):
        x0 = gap + i * (w + gap)
        y0 = gap + title_band
        canvas.paste(Image.fromarray(img), (x0, y0))
        # centre title
        bbox = draw.textbbox((0, 0), title, font=font)
        tw = bbox[2] - bbox[0]
        tx = x0 + (w - tw) // 2
        ty = gap + max(0, (title_band - (bbox[3] - bbox[1])) // 2 - 2)
        draw.text((tx, ty), title, fill=(20, 20, 20), font=font)

    canvas.save(out_path, dpi=(dpi, dpi))


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    input_path = Path(args.input).expanduser().resolve()
    cf_path = Path(args.counterfactual).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if not cf_path.is_file():
        raise FileNotFoundError(f"Counterfactual not found: {cf_path}")

    orig = load_rgb_uint8(input_path)
    cf = resize_to_match(orig, load_rgb_uint8(cf_path))
    prefix = args.prefix

    # ── 1. Difference map ────────────────────────────────────────────────
    diff_rgb = make_diff_map(orig, cf)
    diff_path = outdir / f"{prefix}diff_map.png"
    Image.fromarray(diff_rgb).save(diff_path)
    print(f"Saved difference map → {diff_path}")

    # ── 2. Saliency map (optional, needs classifier) ─────────────────
    saliency_rgb = None
    mask_hard = None
    if args.classifier_checkpoint is not None:
        if args.source_idx is None or args.target_idx is None:
            raise ValueError("--source-idx and --target-idx required with --classifier-checkpoint")

        device = torch.device(args.saliency_device)
        image_size = int(args.saliency_image_size or cf.shape[0])

        # To get the EXACT same gradients as generate_cf.py, we must use the pristine
        # original dataset image, not the quantized 8-bit orig.png.
        pristine_input_path = input_path
        try:
            found_pristine = False

            # 1. Try to find local JSON metadata (e.g. metadata_global_nomask.json)
            import json
            for json_file in input_path.parent.glob("*.json"):
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if "input_path" in data:
                        pristine_candidate = Path(data["input_path"]).expanduser()
                        if pristine_candidate.is_file():
                            pristine_input_path = pristine_candidate
                            print(f"Found pristine input in local JSON: {pristine_input_path}")
                            found_pristine = True
                            break
                if found_pristine:
                    break

            # 2. If not found, try to find global metadata.csv (typically 3 or 4 levels up)
            if not found_pristine:
                for levels_up in [3, 4, 2]:
                    meta_path = input_path.parents[levels_up] / "metadata.csv"
                    if meta_path.is_file():
                        import csv
                        with open(meta_path, "r", encoding="utf-8") as f:
                            reader = csv.DictReader(f)
                            for row in reader:
                                if input_path.name in row.get("orig_path", "") and input_path.parent.name in row.get("orig_path", ""):
                                    pristine_candidate = Path(row["input_path"]).expanduser()
                                    if pristine_candidate.is_file():
                                        pristine_input_path = pristine_candidate
                                        print(f"Found pristine input in metadata.csv: {pristine_input_path}")
                                        found_pristine = True
                                        break
                        if found_pristine:
                            break
        except Exception as e:
            print(f"Could not resolve pristine input: {e}")

        x_pmf = load_pmf_tensor(pristine_input_path, image_size).to(device)

        classifier_bundle = get_classifier_bundle(
            args.classifier_checkpoint, device,
            query_label=args.classifier_query_label,
            classifier_mode=args.classifier_mode,
        )

        mask_bundle = make_mask_bundle_from_pmf_tensor(
            x_pmf=x_pmf,
            source_idx=args.source_idx,
            target_idx=args.target_idx,
            classifier_bundle=classifier_bundle,
            device=device,
            args=args,
        )

        saliency_scalar = mask_bundle["heatmap"][0, 0].detach().cpu().numpy().astype(np.float32)

        # Apply gamma correction to suppress background noise and make the background darker blue
        if args.saliency_gamma != 1.0:
            saliency_scalar = saliency_scalar ** args.saliency_gamma

        # Pure JET heatmap
        saliency_rgb = make_saliency_map(saliency_scalar, target_shape=orig.shape[:2])

        sal_path = outdir / f"{prefix}saliency_map.png"
        Image.fromarray(saliency_rgb).save(sal_path)
        print(f"Saved saliency map → {sal_path}")

        # Overlay version (for convenience)
        saliency_overlay_img = make_saliency_overlay(orig, saliency_rgb, alpha=args.overlay_alpha)
        overlay_path = outdir / f"{prefix}saliency_overlay.png"
        Image.fromarray(saliency_overlay_img).save(overlay_path)
        print(f"Saved saliency overlay → {overlay_path}")

        # ── The editing mask itself: topk -> LCC -> dilate (hard) -> feather (soft).
        # mask_hard is the binary region used for the latent reset; mask_soft is the
        # same region with a feathered edge, used to composite the clean view.
        mask_hard = resize_to_match(
            orig, mask_to_uint8(mask_bundle["mask_hard"][0, 0], orig.shape[:2])
        )
        mask_hard_path = outdir / f"{prefix}mask_binary.png"
        Image.fromarray(mask_hard[..., 0], mode="L").save(mask_hard_path)
        print(f"Saved binary mask → {mask_hard_path}")

        mask_soft = mask_to_uint8(mask_bundle["mask_soft"][0, 0], orig.shape[:2])
        mask_soft_path = outdir / f"{prefix}mask_soft.png"
        Image.fromarray(mask_soft[..., 0], mode="L").save(mask_soft_path)
        print(f"Saved soft mask → {mask_soft_path}")

        overlay_mask_img = make_mask_overlay(orig, mask_hard[..., 0])
        mask_overlay_path = outdir / f"{prefix}mask_overlay.png"
        Image.fromarray(overlay_mask_img).save(mask_overlay_path)
        print(f"Saved mask overlay → {mask_overlay_path}")

    # ── 3. Panel ─────────────────────────────────────────────────────────
    if not args.no_panel:
        panels = [
            (orig, "Input Image"),
            (cf, "Counterfactual"),
        ]
        if saliency_rgb is not None:
            panels.insert(1, (saliency_rgb, "Saliency Map"))
        if mask_hard is not None:
            panels.insert(2, (mask_hard, "Mask"))
        panels.append((diff_rgb, "Difference Map"))

        panel_path = outdir / f"{prefix}panel.png"
        make_panel(panels, panel_path)
        print(f"Saved panel → {panel_path}")


if __name__ == "__main__":
    main()
