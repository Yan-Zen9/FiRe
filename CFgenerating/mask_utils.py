from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms.functional import gaussian_blur


_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]
_LEGACY_MEAN = [0.5, 0.5, 0.5]
_LEGACY_STD = [0.5, 0.5, 0.5]
_LEGACY_QUERY_LABEL = 31
_CELEBAHQ_QUERY_LABEL_TO_INDEX = {20: 0, 31: 1, 39: 2}


class Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class LegacyDenseNet121(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.feat_extract = models.densenet121(weights=None)
        self.feat_extract.classifier = Identity()
        self.output_size = 1024

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.feat_extract(x)


class LegacyCelebABinaryClassifier(nn.Module):
    def __init__(
        self,
        checkpoint_path: str,
        query_label: int = _LEGACY_QUERY_LABEL,
        *,
        state_dict_payload: dict | None = None,
    ) -> None:
        super().__init__()
        self.feat_extract = LegacyDenseNet121()
        self.classifier = nn.Linear(self.feat_extract.output_size, 40)
        self.query_label = int(query_label)

        payload = state_dict_payload if state_dict_payload is not None else _load_checkpoint(checkpoint_path)
        self.feat_extract.load_state_dict(payload['feat_extract'])
        self.classifier.load_state_dict(payload['classifier'])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feat_extract(x)
        logits40 = self.classifier(feat)
        query_logit = logits40[:, self.query_label:self.query_label + 1]
        return torch.cat([-query_logit, query_logit], dim=1)


class CelebAHQBinaryClassifier(nn.Module):
    def __init__(
        self,
        checkpoint_path: str,
        query_label: int = _LEGACY_QUERY_LABEL,
        *,
        state_dict: dict[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if int(query_label) not in _CELEBAHQ_QUERY_LABEL_TO_INDEX:
            raise ValueError(
                'CelebA-HQ classifier supports only query labels 20 (Male), 31 (Smile), or 39 (Young).'
            )
        self.feat_extract = LegacyDenseNet121()
        self.classifier = nn.Linear(self.feat_extract.output_size, len(_CELEBAHQ_QUERY_LABEL_TO_INDEX))
        self.query_label = int(query_label)
        self.query_index = _CELEBAHQ_QUERY_LABEL_TO_INDEX[self.query_label]

        payload = state_dict if state_dict is not None else _strip_prefixes(
            _load_checkpoint(checkpoint_path)['model_state_dict']
        )
        missing, unexpected = self.load_state_dict(payload, strict=False)
        if missing:
            raise ValueError(f'Missing keys when loading CelebA-HQ classifier: {missing[:5]}')
        if unexpected:
            raise ValueError(f'Unexpected keys when loading CelebA-HQ classifier: {unexpected[:5]}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feat_extract(x)
        logits3 = self.classifier(feat)
        query_logit = logits3[:, self.query_index:self.query_index + 1]
        return torch.cat([-query_logit, query_logit], dim=1)


class StandardDenseNetClassifier(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.model = models.densenet121(weights=None)
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def _strip_prefixes(state_dict: dict[str, torch.Tensor], prefixes: tuple[str, ...] = ('module.', 'model.')) -> dict[str, torch.Tensor]:
    normalized = dict(state_dict)
    for prefix in prefixes:
        if normalized and all(key.startswith(prefix) for key in normalized):
            normalized = {key[len(prefix):]: value for key, value in normalized.items()}
    return normalized


def _load_checkpoint(checkpoint_path: str):
    return torch.load(checkpoint_path, map_location='cpu', weights_only=False)


def _detect_classifier_mode(
    payload: dict,
    checkpoint_path: str,
    classifier_mode: str,
    query_label: int,
) -> str:
    if classifier_mode not in {'auto', 'legacy_celeba', 'celebahq'}:
        raise ValueError(f'Unsupported classifier_mode: {classifier_mode}')
    if classifier_mode != 'auto':
        return classifier_mode

    if 'feat_extract' in payload and 'classifier' in payload:
        return 'legacy_celeba'

    if 'model_state_dict' in payload:
        state_dict = _strip_prefixes(payload['model_state_dict'])
        weight = state_dict.get('classifier.weight')
        lower_path = checkpoint_path.lower()
        if (
            weight is not None
            and int(weight.shape[0]) == len(_CELEBAHQ_QUERY_LABEL_TO_INDEX)
            and int(query_label) in _CELEBAHQ_QUERY_LABEL_TO_INDEX
            and 'celebamaskhq' in lower_path
        ):
            return 'celebahq'

    return 'auto'


def load_model(
    checkpoint_path: str,
    device: torch.device,
    *,
    query_label: int = _LEGACY_QUERY_LABEL,
    classifier_mode: str = 'auto',
    checkpoint_payload: dict | None = None,
):
    payload = checkpoint_payload if checkpoint_payload is not None else _load_checkpoint(checkpoint_path)
    resolved_mode = _detect_classifier_mode(payload, checkpoint_path, classifier_mode, int(query_label))

    if resolved_mode == 'legacy_celeba':
        model = LegacyCelebABinaryClassifier(
            checkpoint_path, query_label=query_label, state_dict_payload=payload
        ).to(device).eval()
        classes = ['negative', 'positive']
        preprocess = None
        return model, classes, preprocess, 128, int(query_label)

    if isinstance(payload, dict) and 'model_state_dict' in payload:
        state_dict = _strip_prefixes(payload['model_state_dict'])
        if resolved_mode == 'celebahq':
            model = CelebAHQBinaryClassifier(
                checkpoint_path,
                query_label=query_label,
                state_dict=state_dict,
            ).to(device).eval()
            classes = ['negative', 'positive']
            preprocess = None
            return model, classes, preprocess, 256, int(query_label)
        weight = state_dict.get('classifier.weight')
        if weight is None:
            raise ValueError(f'Could not infer classifier head size from checkpoint: {checkpoint_path}')
        num_classes = int(weight.shape[0])
        model = StandardDenseNetClassifier(num_classes=num_classes)
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device).eval()
        classes = list(range(num_classes))
        preprocess = None
        return model, classes, preprocess, 128, None

    raise ValueError(f'Unsupported classifier checkpoint format: {checkpoint_path}')


def _infer_norm_from_payload(
    payload: dict,
    *,
    source_path: str | None = None,
    classifier_mode: str = 'auto',
    query_label: int = _LEGACY_QUERY_LABEL,
) -> tuple[torch.Tensor, torch.Tensor]:
    if 'feat_extract' in payload and 'classifier' in payload:
        return torch.tensor(_LEGACY_MEAN, dtype=torch.float32), torch.tensor(_LEGACY_STD, dtype=torch.float32)
    if 'model_state_dict' in payload:
        resolved_mode = _detect_classifier_mode(payload, source_path or '', classifier_mode, int(query_label))
        if resolved_mode == 'celebahq':
            return torch.tensor(_LEGACY_MEAN, dtype=torch.float32), torch.tensor(_LEGACY_STD, dtype=torch.float32)
        return torch.tensor(_MEAN, dtype=torch.float32), torch.tensor(_STD, dtype=torch.float32)
    suffix = f': {source_path}' if source_path else ''
    raise ValueError(f'Unsupported classifier checkpoint format{suffix}')


def get_classifier_bundle(
    checkpoint_path: str,
    device: torch.device,
    query_label: int = _LEGACY_QUERY_LABEL,
    classifier_mode: str = 'auto',
):
    payload = _load_checkpoint(checkpoint_path)
    if not isinstance(payload, dict):
        raise ValueError(f'Unsupported classifier checkpoint type: {type(payload)!r}')
    mean, std = _infer_norm_from_payload(
        payload,
        source_path=checkpoint_path,
        classifier_mode=classifier_mode,
        query_label=int(query_label),
    )
    cls_model, _, preprocess, _, _ = load_model(
        checkpoint_path,
        device,
        query_label=int(query_label),
        classifier_mode=classifier_mode,
        checkpoint_payload=payload,
    )
    cls_model.eval()
    return {
        'model': cls_model,
        'preprocess': preprocess,
        'mean': mean.to(device),
        'std': std.to(device),
    }


def normalize_for_classifier(x_pmf: torch.Tensor, classifier_bundle) -> torch.Tensor:
    x_01 = ((x_pmf + 1.0) / 2.0).clamp(0.0, 1.0)
    mean = classifier_bundle['mean'].to(device=x_pmf.device, dtype=x_pmf.dtype).view(1, 3, 1, 1)
    std = classifier_bundle['std'].to(device=x_pmf.device, dtype=x_pmf.dtype).view(1, 3, 1, 1)
    return (x_01 - mean) / std


def heatmap_to_tensor(soft_map: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(soft_map, dtype=np.float32)).unsqueeze(0)


def _jet(heatmap_2d: np.ndarray) -> np.ndarray:
    arr = np.clip(heatmap_2d, 0.0, 1.0)
    rgb = cv2.applyColorMap((arr * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def heatmap_scalar_to_rgb(heatmap: torch.Tensor) -> torch.Tensor:
    heatmap_2d = heatmap.detach().float().cpu().squeeze().numpy()
    rgb = _jet(heatmap_2d).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1)


def mask_to_rgb(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    return mask.repeat(3, 1, 1)


def normalize_heatmap(heatmap: torch.Tensor) -> torch.Tensor:
    heatmap = heatmap.detach().float().clamp_min(0.0)
    if heatmap.ndim == 3:
        heatmap = heatmap.unsqueeze(1)
    max_val = heatmap.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return (heatmap / max_val).clamp(0.0, 1.0)


def _stack_mask_bundles(mask_bundle_list: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not mask_bundle_list:
        raise ValueError('mask_bundle_list cannot be empty')
    keys = tuple(mask_bundle_list[0].keys())
    return {key: torch.cat([bundle[key] for bundle in mask_bundle_list], dim=0) for key in keys}


# =========================================================================
# Mask generation: single semantic mask, two forms.
#
# Pipeline per sample:
#   topk -> LCC -> dilate(r)  -> mask_hard  (0/1, used for z reset / projection)
#                -> feather(w) -> mask_soft (0..1, used for x_view compositing)
# mask_hard and mask_soft are the same region, just with a sharp vs. feathered
# edge. This gives smooth pixel blending while keeping latent guidance crisp.
# =========================================================================

def _topk_binarize(heat_np: np.ndarray, topk_percent: float) -> np.ndarray:
    flat = heat_np.reshape(-1)
    if flat.size == 0:
        return np.zeros_like(heat_np, dtype=np.float32)
    k = max(1, int(round(flat.size * float(topk_percent) / 100.0)))
    k = min(k, flat.size)
    threshold = float(np.partition(flat, flat.size - k)[flat.size - k])
    return (heat_np >= threshold).astype(np.float32)


def _gaussian_blur_np(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return arr.astype(np.float32)
    return cv2.GaussianBlur(arr.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)


def _largest_connected_component(mask_np: np.ndarray) -> np.ndarray:
    mask_uint8 = (mask_np > 0.5).astype(np.uint8)
    if mask_uint8.sum() == 0:
        return mask_uint8.astype(np.float32)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    if num_labels <= 1:
        return mask_uint8.astype(np.float32)
    largest_id = max(range(1, num_labels), key=lambda idx: stats[idx, cv2.CC_STAT_AREA])
    return (labels == largest_id).astype(np.float32)


def _dilate_binary(core_np: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or core_np.sum() == 0:
        return core_np.astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(core_np.astype(np.uint8), kernel, iterations=1).astype(np.float32)


def _feather_from_hard(hard_np: np.ndarray, core_np: np.ndarray, feather_width: int) -> np.ndarray:
    """Build mask_soft: 1 inside core, linear 0..1 ramp across (hard \\ core) ring, 0 outside hard."""
    if feather_width <= 0 or hard_np.sum() == 0:
        return hard_np.astype(np.float32)
    ring = (hard_np > 0.5) & (core_np < 0.5)
    if not ring.any():
        return hard_np.astype(np.float32)
    # distance from every pixel inside `hard` to the nearest pixel OUTSIDE `hard`.
    # In the ring, that distance = how far we are from the outer boundary, i.e. closer
    # to the core -> larger distance -> larger alpha. The distance is clipped to
    # feather_width so alpha reaches 1.0 exactly at the core edge.
    dist_to_outer = cv2.distanceTransform(hard_np.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.zeros_like(dist_to_outer, dtype=np.float32)
    alpha[core_np > 0.5] = 1.0
    alpha[ring] = np.clip(dist_to_outer[ring] / float(max(feather_width, 1)), 0.0, 1.0)
    return alpha.astype(np.float32)


def build_mask_bundle_from_heatmap(heatmap: torch.Tensor, args, device: torch.device | None = None):
    heatmap = normalize_heatmap(heatmap)
    if device is None:
        device = heatmap.device
    heatmap = heatmap.to(device)

    topk_percent = float(getattr(args, 'mask_topk_percent', 5.0))
    dilate_radius = int(getattr(args, 'mask_dilate_radius', 2))
    feather_width = int(getattr(args, 'mask_feather_width', 3))

    mask_hard_list = []
    mask_soft_list = []
    heatmap_rgbs = []

    for idx in range(heatmap.shape[0]):
        heat_np = heatmap[idx, 0].detach().cpu().numpy().astype(np.float32)
        topk_np = _topk_binarize(heat_np, topk_percent)
        core_np = _largest_connected_component(topk_np)
        hard_np = _dilate_binary(core_np, dilate_radius)
        soft_np = _feather_from_hard(hard_np, core_np, feather_width)

        mask_hard_list.append(torch.from_numpy(hard_np).float())
        mask_soft_list.append(torch.from_numpy(soft_np).float())
        heatmap_rgbs.append(heatmap_scalar_to_rgb(heatmap[idx]))

    return {
        'heatmap': heatmap,
        'heatmap_rgb': torch.stack(heatmap_rgbs, dim=0).to(device),
        'mask_hard': torch.stack(mask_hard_list, dim=0).unsqueeze(1).to(device),
        'mask_soft': torch.stack(mask_soft_list, dim=0).unsqueeze(1).to(device),
    }


def _objective_score(logits: torch.Tensor, target_cls: int, source_cls: int, objective: str) -> torch.Tensor:
    target = logits[:, int(target_cls)]
    source = logits[:, int(source_cls)]
    if objective == 'target_only':
        return target
    if objective == 'source_only':
        return source
    if objective == 'target_minus_source':
        return target - source
    if objective == 'source_minus_target':
        return source - target
    raise ValueError(f'Unknown attribution objective: {objective}')


def _grad_accum(
    model,
    input_tensor: torch.Tensor,
    target_cls: int,
    source_cls: int,
    objective: str,
    n_smooth: int,
    noise_level: float,
) -> torch.Tensor:
    """SmoothGrad: mean over n_smooth noisy copies of the input.

    Batched the same way as `CFgenerating_1/mask_utils.py`: `repeat_interleave`
    on dim0, one classifier forward, `sum` score, one backward, then `mean` over
    the smooth axis (O(1) forward+backward w.r.t. n_smooth, not a Python loop).
    """
    n_samples = max(int(n_smooth), 1)
    base = input_tensor.detach()
    batch_size = base.shape[0]
    x = base.repeat_interleave(n_samples, dim=0)
    if noise_level > 0:
        x = x + float(noise_level) * torch.randn_like(x)
    x = x.detach().requires_grad_(True)
    logits = model(x)
    total_score = _objective_score(
        logits, target_cls=target_cls, source_cls=source_cls, objective=objective
    ).sum()
    grad = torch.autograd.grad(
        total_score, x, retain_graph=False, create_graph=False
    )[0]
    grad = grad.view(batch_size, n_samples, *base.shape[1:]).mean(dim=1)
    return grad.detach()


def _ig_accum(
    model,
    input_tensor: torch.Tensor,
    target_cls: int,
    source_cls: int,
    objective: str,
    n_steps: int,
    batch_size: int,
    n_smooth: int,
    noise_level: float,
) -> torch.Tensor:
    del batch_size
    n_samples = max(int(n_smooth), 1)
    n_steps = max(int(n_steps), 1)
    b, c, h, w = input_tensor.shape
    device, dtype = input_tensor.device, input_tensor.dtype
    base = torch.zeros_like(input_tensor)
    if noise_level > 0:
        noise = float(noise_level) * torch.randn(
            n_samples, b, c, h, w, device=device, dtype=dtype
        )
    else:
        noise = torch.zeros(n_samples, b, c, h, w, device=device, dtype=dtype)
    x_aug = input_tensor.detach().unsqueeze(0) + noise
    diff = x_aug - base.unsqueeze(0)
    grad_sum = torch.zeros_like(x_aug)
    for step in range(1, n_steps + 1):
        alpha = float(step) / float(n_steps)
        interp = (base.unsqueeze(0) + alpha * diff).detach()
        interp_flat = interp.reshape(n_samples * b, c, h, w).requires_grad_(True)
        logits = model(interp_flat)
        score_vec = _objective_score(
            logits, target_cls=target_cls, source_cls=source_cls, objective=objective
        )
        total_score = score_vec.sum()
        grad_flat = torch.autograd.grad(
            total_score, interp_flat, retain_graph=False, create_graph=False
        )[0]
        grad_sum = grad_sum + grad_flat.view(n_samples, b, c, h, w).detach()
    total_attr = diff * (grad_sum / float(n_steps))
    return total_attr.mean(dim=0)


def _soft_map(attr: torch.Tensor, smooth_sigma: float) -> np.ndarray:
    grad_mag = attr.detach().abs()
    if grad_mag.ndim == 4:
        grad_mag = grad_mag.mean(dim=1)
    soft = grad_mag.squeeze(0).detach().cpu().numpy().astype(np.float32)
    if smooth_sigma > 0:
        soft = _gaussian_blur_np(soft, sigma=float(smooth_sigma))
    soft = soft - float(soft.min())
    denom = max(float(soft.max()), 1e-6)
    soft = soft / denom
    return soft.astype(np.float32)


def _compute_attr_from_input(input_tensor: torch.Tensor, source_idx: int, target_idx: int, classifier_bundle, args) -> torch.Tensor:
    model = classifier_bundle['model']
    method = getattr(args, 'mask_attribution_method', 'grad')

    if method == 'ig':
        return _ig_accum(
            model=model,
            input_tensor=input_tensor,
            target_cls=target_idx,
            source_cls=source_idx,
            objective=getattr(args, 'mask_objective', 'target_only'),
            n_steps=args.ig_steps,
            batch_size=args.ig_batch_size,
            n_smooth=args.n_smooth,
            noise_level=args.noise_level,
        )

    if method == 'grad':
        return _grad_accum(
            model=model,
            input_tensor=input_tensor,
            target_cls=target_idx,
            source_cls=source_idx,
            objective=getattr(args, 'mask_objective', 'target_only'),
            n_smooth=args.n_smooth,
            noise_level=args.noise_level,
        )

    raise ValueError(f'Unknown mask attribution method: {method}')


def make_mask_bundle_from_pmf_tensor(
    x_pmf: torch.Tensor,
    source_idx: int,
    target_idx: int,
    classifier_bundle,
    device: torch.device,
    args,
):
    input_tensor = normalize_for_classifier(x_pmf.to(device), classifier_bundle)
    attr = _compute_attr_from_input(input_tensor, source_idx, target_idx, classifier_bundle, args)
    soft_map = _soft_map(attr, args.smooth_sigma)
    heatmap_tensor = heatmap_to_tensor(soft_map).to(device).unsqueeze(0)
    return build_mask_bundle_from_heatmap(heatmap_tensor, args=args, device=device)


def make_mask_bundle_batch_from_pmf_batch(
    x_pmf_batch: torch.Tensor,
    source_idx_batch: torch.Tensor,
    target_idx_batch: torch.Tensor,
    classifier_bundle,
    device: torch.device,
    args,
):
    bundles = []
    for idx in range(x_pmf_batch.shape[0]):
        bundles.append(
            make_mask_bundle_from_pmf_tensor(
                x_pmf=x_pmf_batch[idx:idx + 1],
                source_idx=int(source_idx_batch[idx].item()),
                target_idx=int(target_idx_batch[idx].item()),
                classifier_bundle=classifier_bundle,
                device=device,
                args=args,
            )
        )
    return _stack_mask_bundles(bundles)


__all__ = [
    'build_mask_bundle_from_heatmap',
    'get_classifier_bundle',
    'heatmap_scalar_to_rgb',
    'load_model',
    'make_mask_bundle_batch_from_pmf_batch',
    'make_mask_bundle_from_pmf_tensor',
    'mask_to_rgb',
    'normalize_for_classifier',
    'normalize_heatmap',
]
