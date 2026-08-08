import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets
import os
from PIL import Image
import logging

logger = logging.getLogger(__name__)

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


class DummyDataset(torch.utils.data.Dataset):
    """Dummy dataset for testing when no real data is available."""
    def __init__(self, size=256, in_channels=3, num_samples=1000, num_classes=1000):
        self.size = size
        self.in_channels = in_channels
        self.num_samples = num_samples
        self.num_classes = num_classes

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        img = torch.randn(self.in_channels, self.size, self.size)
        img = torch.clamp(img, -1, 1)
        label = torch.randint(0, self.num_classes, (1,)).item()
        return img, label


class HuggingFaceImageNet(torch.utils.data.Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        try:
            item = self.dataset[idx]
            image = item['image']
            label = item['label']

            if image.mode != 'RGB':
                image = image.convert('RGB')

            if self.transform:
                image = self.transform(image)

            return image, label
        except Exception as e:
            logger.error(f"Error loading image at index {idx}: {e}")
            if idx + 1 < len(self):
                return self.__getitem__(idx + 1)
            return torch.zeros(3, 256, 256), 0


def _get_transforms(config, train=True):
    """
    Build transforms based on config.
    Adapts automatically for RGB (in_channels=3) vs grayscale (in_channels=1).
    """
    in_channels = getattr(config, 'in_channels', 3)
    image_size = getattr(config, 'image_size', 256)

    transform_list = []

    if train:
        transform_list.extend([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
        ])
        # Optional medical-imaging augmentations (configurable)
        if getattr(config, 'use_random_affine', False):
            transform_list.append(
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05))
            )
    else:
        transform_list.extend([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
        ])

    # Grayscale conversion (must come before ToTensor)
    if in_channels == 1:
        transform_list.append(transforms.Grayscale(num_output_channels=1))

    transform_list.append(transforms.ToTensor())

    # Normalize to [-1, 1]
    if in_channels == 1:
        transform_list.append(transforms.Normalize(mean=[0.5], std=[0.5]))
    else:
        transform_list.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))

    return transforms.Compose(transform_list)


def get_loader(config, train=True):
    """
    Build a DataLoader based on config.

    Supports:
    - ImageFolder (standard folder with class subdirectories)
    - HuggingFace datasets (parquet format)
    - Dummy dataset (fallback for testing)

    Automatically handles RGB vs grayscale via config.in_channels.
    """
    in_channels = getattr(config, 'in_channels', 3)
    image_size = getattr(config, 'image_size', 256)
    num_classes = getattr(config, 'num_classes', 1001) - 1  # Subtract null class

    transform = _get_transforms(config, train=train)

    dataset = None
    sampler = None
    shuffle = train

    # Try to load data
    if hasattr(config, 'data_path') and os.path.exists(config.data_path):
        # Check for ImageFolder structure (train/val/test subdirectories)
        split = 'train' if train else 'val'
        split_path = os.path.join(config.data_path, split)

        if os.path.exists(split_path):
            # ImageFolder: expects class subdirectories
            logger.info(f"Loading ImageFolder from {split_path}")
            dataset = datasets.ImageFolder(split_path, transform=transform)
            logger.info(f"Loaded {split} split with {len(dataset)} samples, "
                       f"{len(dataset.classes)} classes: {dataset.classes}")
            if (
                train
                and getattr(config, 'balanced_sampling', False)
                and hasattr(dataset, 'targets')
            ):
                targets = torch.as_tensor(dataset.targets, dtype=torch.long)
                class_counts = torch.bincount(
                    targets, minlength=len(getattr(dataset, 'classes', []))
                ).clamp_min(1)
                class_weights = 1.0 / class_counts.float()
                sample_weights = class_weights[targets].double()
                num_samples = int(
                    getattr(config, 'balanced_num_samples', len(sample_weights))
                )
                sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=num_samples,
                    replacement=bool(
                        getattr(config, 'balanced_sampling_replacement', True)
                    ),
                )
                shuffle = False
                logger.info(
                    "Enabled balanced sampling for train split: "
                    f"class_counts={class_counts.tolist()}, "
                    f"num_samples={num_samples}"
                )

        elif _is_hf_dataset(config.data_path) and load_dataset is not None:
            # HuggingFace dataset
            try:
                logger.info(f"Loading HF dataset from {config.data_path}...")
                hf_ds = load_dataset(config.data_path, split=split)
                dataset = HuggingFaceImageNet(hf_ds, transform=transform)
                logger.info(f"Loaded {split} split with {len(dataset)} samples.")
            except Exception as e:
                logger.warning(f"Failed to load HF dataset: {e}")

    # Fallback to dummy
    if dataset is None:
        logger.warning(f"Data path not found or not supported. Using Dummy Dataset.")
        dataset = DummyDataset(
            size=image_size,
            in_channels=in_channels,
            num_classes=num_classes,
        )

    loader = DataLoader(
        dataset,
        batch_size=getattr(config, 'micro_batch_size', 32),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    return loader


def _is_hf_dataset(path):
    """Check if directory looks like a HuggingFace dataset."""
    if not os.path.isdir(path):
        return False
    return (
        any(f.endswith('.parquet') for f in os.listdir(path))
        or os.path.exists(os.path.join(path, 'dataset_dict.json'))
        or os.path.exists(os.path.join(path, 'data'))
    )
