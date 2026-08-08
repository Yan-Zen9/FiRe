from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from CFgenerating.core import add_noise
from CFgenerating.dataloader import to_display_range


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Export a single image after adding noise x_t = (1 - t) * x + t * eps.')
    parser.add_argument('--input', required=True, help='Path to the input image.')
    parser.add_argument('--output', required=True, help='Path to save the noised image.')
    parser.add_argument('--image_size', type=int, default=256, help='Resize and center-crop size.')
    parser.add_argument('--noise_level', type=float, default=0.4, help='Noise level t in x_t = (1 - t) * x + t * eps.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for eps sampling.')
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


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def main() -> None:
    args = parse_args()
    if not (0.0 < args.noise_level <= 1.0):
        raise ValueError(f'--noise_level must be in (0, 1], got {args.noise_level}')

    set_seed(args.seed)
    device = resolve_device(args.device)

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.open(input_path).convert('RGB')
    x_orig = build_transform(args.image_size)(image).unsqueeze(0).to(device)
    eps = torch.randn_like(x_orig)
    x_t = add_noise(x_orig, t0=float(args.noise_level), eps=eps).detach().cpu()[0]

    save_image(to_display_range(x_t), output_path)
    print(f'Saved noised image to: {output_path}')


if __name__ == '__main__':
    main()
