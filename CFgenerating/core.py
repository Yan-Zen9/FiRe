from __future__ import annotations

from pathlib import Path
import logging
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.models import VGG19_Weights, vgg19
except ImportError:  # pragma: no cover
    VGG19_Weights = None
    from torchvision.models import vgg19


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / 'src'
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from pmf.config import get_config
from pmf.dit import DiT
from pmf.pixel_mean_flow import PixelMeanFlow

from CFgenerating.mask_utils import make_mask_bundle_batch_from_pmf_batch, normalize_for_classifier


logger = logging.getLogger(__name__)

# Inner-step adaptive guidance: first step uses this fraction of guidance_scale
# when target prob is not applied (see _adaptive_guidance_scale).
_ADAPTIVE_FIRST_STEP_FRACTION = 0.3


def _build_dit(config) -> DiT:
    return DiT(
        input_size=config.image_size,
        patch_size=config.patch_size,
        in_channels=config.in_channels,
        hidden_size=config.hidden_size,
        depth=config.depth,
        num_heads=config.num_heads,
        mlp_ratio=config.mlp_ratio,
        class_dropout_prob=config.class_dropout_prob,
        num_classes=config.num_classes,
        learn_sigma=config.learn_sigma,
        bottleneck_dim=getattr(config, 'bottleneck_dim', 128),
        aux_depth=getattr(config, 'aux_depth', 8),
        aux_mid_channels=getattr(config, 'aux_mid_channels', 128),
    )


def _normalize_checkpoint_state(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    num_prefixed = sum(key.startswith('model.') for key in state_dict)
    if num_prefixed and num_prefixed * 2 >= len(state_dict):
        logger.info("Detected PixelMeanFlow-wrapped checkpoint. Stripping 'model.' prefix.")
        return {
            key[len('model.'):]: value
            for key, value in state_dict.items()
            if key.startswith('model.')
        }
    return state_dict


def load_pmf_model(config_path: str, checkpoint_path: str, device: torch.device):
    config = get_config(config_path)
    model = _build_dit(config)

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f'Unsupported checkpoint type: {type(checkpoint)!r}')

    checkpoint = _normalize_checkpoint_state(checkpoint)
    missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    if missing:
        logger.warning('Missing %d keys when loading checkpoint. First few: %s', len(missing), missing[:5])
    if unexpected:
        logger.warning(
            'Unexpected %d keys when loading checkpoint. First few: %s',
            len(unexpected),
            unexpected[:5],
        )
    if not missing and not unexpected:
        logger.info('Checkpoint loaded with exact key match.')

    model.to(device)
    model.eval()

    pmf_model = PixelMeanFlow(model, config)
    pmf_model.to(device)
    pmf_model.eval()
    return pmf_model, config


class ImageNetNormalizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.clamp(-1.0, 1.0) + 1.0) / 2.0
        return (x - self.mean) / self.std


class VGGFeaturePerceptualLoss(nn.Module):
    """MaskDiME-style perceptual loss on full blended views."""

    def __init__(self, layer: int = 18) -> None:
        super().__init__()
        if VGG19_Weights is not None:
            backbone = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        else:  # pragma: no cover
            backbone = vgg19(pretrained=True)
        features = list(backbone.features.children())[:layer]
        self.normalizer = ImageNetNormalizer()
        self.model = nn.Sequential(*features).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(self.normalizer(x))

    def forward(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor | None = None,
        *,
        feat1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        f0 = self.encode(x0)
        if feat1 is None:
            if x1 is None:
                raise ValueError('Either x1 or feat1 must be provided.')
            feat1 = self.encode(x1)
        return F.mse_loss(f0.flatten(1), feat1.flatten(1), reduction='none').mean(dim=1)


def add_noise(x_orig: torch.Tensor, t0: float, eps: torch.Tensor) -> torch.Tensor:
    return (1.0 - t0) * x_orig + t0 * eps


def total_variation(x: torch.Tensor) -> torch.Tensor:
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return dx.abs().mean(dim=(1, 2, 3)) + dy.abs().mean(dim=(1, 2, 3))


def normalize_gradient(grad: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == 'mean_abs':
        scale = grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
        return grad / scale
    if mode == 'l2':
        scale = grad.square().sum(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
        return grad / scale
    if mode == 'none':
        return grad
    raise ValueError(f'Unknown grad normalization mode: {mode}')


def classifier_target_prob(classifier_bundle, x_pmf: torch.Tensor, y_target: torch.Tensor) -> torch.Tensor:
    cls_model = classifier_bundle['model']
    with torch.no_grad():
        logits = cls_model(normalize_for_classifier(x_pmf, classifier_bundle))
        probs = torch.softmax(logits, dim=1)
        return probs.gather(1, y_target.view(-1, 1)).squeeze(1)


def pmf_predict_clean(base_model, z_t: torch.Tensor, y_target: torch.Tensor, t_scalar: float, null_class: int, cfg_scale: float) -> torch.Tensor:
    batch_size = z_t.shape[0]
    device = z_t.device
    dtype = z_t.dtype
    t = torch.full((batch_size,), float(t_scalar), device=device, dtype=dtype)
    r = torch.zeros_like(t)

    if cfg_scale != 1.0:
        y_null = torch.full_like(y_target, null_class)
        z_in = torch.cat([z_t, z_t], dim=0)
        t_in = torch.cat([t, t], dim=0)
        r_in = torch.cat([r, r], dim=0)
        y_in = torch.cat([y_target, y_null], dim=0)
        w_in = torch.full((2 * batch_size,), float(cfg_scale), device=device, dtype=dtype)
        x_pred = base_model.forward_with_aux(z_in, t_in, r_in, y_in, w=w_in, cfg_interval=None)
        x_cond, x_uncond = x_pred.chunk(2, dim=0)
        return x_uncond + cfg_scale * (x_cond - x_uncond)

    return base_model.forward_with_aux(z_t, t, r, y_target, w=None, cfg_interval=None)


def pmf_predict_step(base_model, z_t: torch.Tensor, y_target: torch.Tensor, t_scalar: float, r_scalar: float, null_class: int, cfg_scale: float) -> torch.Tensor:
    batch_size = z_t.shape[0]
    device = z_t.device
    dtype = z_t.dtype
    t = torch.full((batch_size,), float(t_scalar), device=device, dtype=dtype)
    r = torch.full((batch_size,), float(r_scalar), device=device, dtype=dtype)

    if cfg_scale != 1.0:
        y_null = torch.full_like(y_target, null_class)
        z_in = torch.cat([z_t, z_t], dim=0)
        t_in = torch.cat([t, t], dim=0)
        r_in = torch.cat([r, r], dim=0)
        y_in = torch.cat([y_target, y_null], dim=0)
        w_in = torch.full((2 * batch_size,), float(cfg_scale), device=device, dtype=dtype)
        x_pred = base_model.forward(z_in, t_in, r_in, y_in, w=w_in, cfg_interval=None)
        x_cond, x_uncond = x_pred.chunk(2, dim=0)
        return x_uncond + cfg_scale * (x_cond - x_uncond)

    return base_model.forward(z_t, t, r, y_target, w=None, cfg_interval=None)


def replace_background_with_reference(
    state: torch.Tensor,
    x_orig: torch.Tensor,
    mask: torch.Tensor,
    ref_level: float,
    eps: torch.Tensor,
) -> torch.Tensor:
    ref_state = add_noise(x_orig, t0=float(ref_level), eps=eps)
    return mask * state + (1.0 - mask) * ref_state


def _adaptive_guidance_scale(
    base_scale: float,
    current_target_prob: torch.Tensor,
    step_idx: int,
    total_steps: int,
    threshold: float,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Single global adaptive step size.

    First step: _ADAPTIVE_FIRST_STEP_FRACTION * base (warm-up).
    Later steps: base * (step_idx / total_steps) * max(0, (threshold - p) / threshold)

    The factor shrinks as p approaches the early-stop threshold and grows with
    step index, so easy samples slow down while hard samples keep stepping.
    """
    base = float(base_scale)
    if step_idx == 0 or current_target_prob is None:
        return torch.full(
            (batch_size,),
            _ADAPTIVE_FIRST_STEP_FRACTION * base,
            dtype=dtype,
            device=device,
        )
    progress = float(step_idx) / float(max(int(total_steps), 1))
    thr = float(max(threshold, 1e-6))
    gap_ratio = ((thr - current_target_prob.to(dtype=dtype, device=device)) / thr).clamp_min(0.0)
    return base * progress * gap_ratio


def compute_joint_terms(
    perceptual_model,
    classifier_bundle,
    x_hat: torch.Tensor,
    x_orig: torch.Tensor,
    mask: torch.Tensor,
    y_target: torch.Tensor,
    args,
    orig_perc_feat: torch.Tensor | None = None,
):
    x_view = mask * x_hat + (1.0 - mask) * x_orig
    logits = classifier_bundle['model'](normalize_for_classifier(x_view, classifier_bundle))
    probs = torch.softmax(logits, dim=1).gather(1, y_target.view(-1, 1)).squeeze(1)

    cls_loss = F.cross_entropy(logits, y_target, reduction='none')
    if perceptual_model is not None and args.lambda_perc > 0.0:
        if orig_perc_feat is not None:
            perc_loss = perceptual_model(x_view, feat1=orig_perc_feat)
        else:
            perc_loss = perceptual_model(x_view, x_orig)
    else:
        perc_loss = torch.zeros_like(cls_loss)
    tv_loss = total_variation(mask * (x_hat - x_orig))

    total = (
        args.lambda_cls * cls_loss
        + args.lambda_perc * perc_loss
        + args.lambda_tv * tv_loss
    )
    metrics = {
        'cls_loss': cls_loss.detach(),
        'perc_loss': perc_loss.detach(),
        'tv_loss': tv_loss.detach(),
        'target_prob': probs.detach(),
    }
    return total, metrics, x_view, cls_loss


def _clone_mask_bundle(mask_bundle: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in mask_bundle.items()}


def refine_state_with_joint_guidance(
    base_model,
    perceptual_model,
    classifier_bundle,
    z_curr: torch.Tensor,
    x_orig: torch.Tensor,
    y_source: torch.Tensor,
    y_target: torch.Tensor,
    mask_bundle: dict[str, torch.Tensor],
    t_scalar: float,
    eps: torch.Tensor,
    null_class: int,
    args,
    mask_source: torch.Tensor | None = None,
    mask_hard_union: torch.Tensor | None = None,
):
    batch_size = z_curr.shape[0]
    device = z_curr.device
    dtype = z_curr.dtype
    mask_state = _clone_mask_bundle(mask_bundle)
    if mask_source is None:
        mask_source = x_orig.detach().clone()
    else:
        mask_source = mask_source.detach().clone()
    # Running union of per-step hard masks; z side uses this so that any region
    # that was ever deemed important stays editable and is not overwritten back
    # to the reference latent. x_view side still uses the current mask_soft.
    seed_hard = mask_state['mask_hard'].detach().clone()
    if mask_hard_union is None:
        mask_hard_union = seed_hard
    else:
        mask_hard_union = torch.maximum(
            mask_hard_union.detach().to(device=device, dtype=seed_hard.dtype), seed_hard
        )
    z_work = replace_background_with_reference(
        z_curr.detach(), x_orig, mask_hard_union.to(dtype=dtype), t_scalar, eps
    )
    with torch.no_grad():
        orig_perc_feat = (
            perceptual_model.encode(x_orig).detach()
            if perceptual_model is not None and args.lambda_perc > 0.0
            else None
        )
    if orig_perc_feat is not None:
        orig_perc_feat = orig_perc_feat.clone()

    active_mask = torch.ones(batch_size, device=device, dtype=torch.bool)
    final_metrics = {
        'cls_loss': torch.zeros(batch_size, device=device, dtype=dtype),
        'perc_loss': torch.zeros(batch_size, device=device, dtype=dtype),
        'tv_loss': torch.zeros(batch_size, device=device, dtype=dtype),
        'target_prob': torch.zeros(batch_size, device=device, dtype=dtype),
        'joint_loss': torch.zeros(batch_size, device=device, dtype=dtype),
        'grad_norm': torch.zeros(batch_size, device=device, dtype=dtype),
        'used_inner_steps': torch.zeros(batch_size, device=device, dtype=torch.long),
        'stopped_early': torch.zeros(batch_size, device=device, dtype=torch.bool),
    }
    final_view = x_orig.detach().clone()
    final_view_locked = torch.zeros(batch_size, device=device, dtype=torch.bool)
    debug_steps = [[] for _ in range(batch_size)] if getattr(args, 'save_debug_steps', False) else None

    for step_idx in range(args.guidance_inner_steps):
        if not active_mask.any():
            break

        active_before_step = active_mask.clone()
        curr_mask_soft = mask_state['mask_soft']
        curr_mask_hard = mask_state['mask_hard']
        z_var = z_work.detach().clone().requires_grad_(True)
        x_hat = pmf_predict_clean(base_model, z_var, y_target, t_scalar, null_class, args.cfg_scale)
        x_view = curr_mask_soft * x_hat + (1.0 - curr_mask_soft) * x_orig

        # One classifier forward per step at most. We need the current target
        # probability for (a) the early-stop check (when step_idx > 0), and
        # (b) the debug log (when --save_debug_steps). Compute it once and
        # share between both consumers.
        need_target_prob = (debug_steps is not None) or (
            step_idx > 0 and args.early_stop_on_flip
        )
        current_target_prob = None
        if need_target_prob:
            with torch.no_grad():
                current_target_prob = classifier_target_prob(
                    classifier_bundle, x_view.detach(), y_target
                )

        if debug_steps is not None:
            target_prob_cpu = current_target_prob.detach().cpu()
            mask_soft_cpu = curr_mask_soft.detach().cpu()
            mask_hard_cpu = curr_mask_hard.detach().cpu()
            heatmap_rgb_cpu = mask_state['heatmap_rgb'].detach().cpu()
            mask_union_cpu = mask_hard_union.detach().cpu()
            x_view_cpu = x_view.detach().cpu()
            # Backfill the previous step's "next preview" with this step's
            # x_view_curr (which is exactly what the previous step's z update
            # produced once the new mask was applied). Avoids one extra DiT
            # forward per inner step that the old debug path was paying.
            for sample_idx in active_before_step.nonzero(as_tuple=False).flatten().tolist():
                if debug_steps[sample_idx]:
                    debug_steps[sample_idx][-1]['x_view_next'] = x_view_cpu[sample_idx]
                debug_steps[sample_idx].append({
                    'step': step_idx + 1,
                    'target_prob': float(target_prob_cpu[sample_idx].item()),
                    'heatmap_rgb': heatmap_rgb_cpu[sample_idx],
                    'mask_soft': mask_soft_cpu[sample_idx, 0],
                    'mask_hard': mask_hard_cpu[sample_idx, 0],
                    'mask_hard_union': mask_union_cpu[sample_idx, 0],
                    'x_view_curr': x_view_cpu[sample_idx],
                })

        if step_idx > 0 and args.early_stop_on_flip:
            flipped_now = active_before_step & (current_target_prob > args.early_stop_target_prob)
            if flipped_now.any():
                flipped_idx = flipped_now.nonzero(as_tuple=False).flatten()
                flipped_joint_loss, flipped_terms, _, _ = compute_joint_terms(
                    perceptual_model=perceptual_model,
                    classifier_bundle=classifier_bundle,
                    x_hat=x_hat[flipped_idx],
                    x_orig=x_orig[flipped_idx],
                    mask=curr_mask_soft[flipped_idx],
                    y_target=y_target[flipped_idx],
                    args=args,
                    orig_perc_feat=orig_perc_feat[flipped_idx] if orig_perc_feat is not None else None,
                )
                final_view[flipped_now] = x_view.detach()[flipped_now]
                final_view_locked[flipped_now] = True
                final_metrics['cls_loss'][flipped_now] = flipped_terms['cls_loss']
                final_metrics['perc_loss'][flipped_now] = flipped_terms['perc_loss']
                final_metrics['tv_loss'][flipped_now] = flipped_terms['tv_loss']
                final_metrics['target_prob'][flipped_now] = flipped_terms['target_prob']
                final_metrics['joint_loss'][flipped_now] = flipped_joint_loss
                final_metrics['used_inner_steps'][flipped_now] = step_idx
                final_metrics['stopped_early'][flipped_now] = True
                if debug_steps is not None:
                    flipped_indices = flipped_now.nonzero(as_tuple=False).flatten().tolist()
                    for sample_idx in flipped_indices:
                        debug_steps[sample_idx][-1]['x_view_next'] = x_view_cpu[sample_idx]
            active_for_update = active_before_step & ~flipped_now
        else:
            active_for_update = active_before_step

        if not active_for_update.any():
            active_mask = active_for_update
            break

        active_idx = active_for_update.nonzero(as_tuple=False).flatten()
        total_loss_vec, _, _, _ = compute_joint_terms(
            perceptual_model=perceptual_model,
            classifier_bundle=classifier_bundle,
            x_hat=x_hat[active_idx],
            x_orig=x_orig[active_idx],
            mask=curr_mask_soft[active_idx],
            y_target=y_target[active_idx],
            args=args,
            orig_perc_feat=orig_perc_feat[active_idx] if orig_perc_feat is not None else None,
        )
        total_loss = total_loss_vec.mean()
        raw_grad_z = torch.autograd.grad(total_loss, z_var, retain_graph=False, create_graph=False)[0]

        if args.dynamic_mask and (step_idx + 1 < args.guidance_inner_steps):
            proposed_subset = make_mask_bundle_batch_from_pmf_batch(
                x_pmf_batch=x_view.detach()[active_idx],
                source_idx_batch=y_source[active_idx],
                target_idx_batch=y_target[active_idx],
                classifier_bundle=classifier_bundle,
                device=device,
                args=args,
            )
            next_mask_state = _clone_mask_bundle(mask_state)
            for key in next_mask_state:
                next_mask_state[key][active_idx] = proposed_subset[key]
            next_mask_source = torch.where(
                active_for_update.view(-1, 1, 1, 1),
                x_view.detach(),
                mask_source,
            )
        else:
            next_mask_state = _clone_mask_bundle(mask_state)
            next_mask_source = mask_source.clone()

        # Accumulate the running union of per-step hard masks. For inactive
        # samples, next_mask_state['mask_hard'] equals the previous mask_hard,
        # which is already in the union, so this is a no-op for them.
        mask_hard_union = torch.maximum(
            mask_hard_union, next_mask_state['mask_hard'].to(dtype=mask_hard_union.dtype)
        )
        z_reset_mask = mask_hard_union.to(dtype=z_var.dtype)
        grad_z = normalize_gradient(raw_grad_z, mode=args.grad_normalize)
        grad_norm = grad_z.square().sum(dim=(1, 2, 3)).sqrt().detach()

        if getattr(args, 'adaptive_guidance', False):
            step_scale = _adaptive_guidance_scale(
                base_scale=args.guidance_scale,
                current_target_prob=current_target_prob,
                step_idx=step_idx,
                total_steps=args.guidance_inner_steps,
                threshold=args.early_stop_target_prob,
                batch_size=batch_size,
                dtype=z_var.dtype,
                device=device,
            )
            z_updated = z_var - step_scale.view(-1, 1, 1, 1) * grad_z
        else:
            z_updated = z_var - args.guidance_scale * grad_z
        z_next = replace_background_with_reference(
            z_updated.detach(), x_orig, z_reset_mask, t_scalar, eps
        )

        z_work = torch.where(active_for_update.view(-1, 1, 1, 1), z_next, z_work)
        mask_state = next_mask_state
        mask_source = next_mask_source
        final_metrics['grad_norm'][active_for_update] = grad_norm[active_for_update]
        final_metrics['used_inner_steps'][active_for_update] = step_idx + 1
        active_mask = active_for_update

    # Recompute the final blended view once at the end for any samples that
    # were not early-stopped. Early-stopped samples keep the exact x_view that
    # triggered the flip check so the judged image and the saved image match.
    # When everything was already locked we can skip the entire forward pass.
    unresolved = ~final_view_locked
    if unresolved.any():
        with torch.no_grad():
            x_final_hat = pmf_predict_clean(base_model, z_work, y_target, t_scalar, null_class, args.cfg_scale)
            _, final_terms, final_view_all, _ = compute_joint_terms(
                perceptual_model=perceptual_model,
                classifier_bundle=classifier_bundle,
                x_hat=x_final_hat,
                x_orig=x_orig,
                mask=mask_state['mask_soft'],
                y_target=y_target,
                args=args,
                orig_perc_feat=orig_perc_feat,
            )
        final_joint_loss = (
            float(args.lambda_cls) * final_terms['cls_loss']
            + float(args.lambda_perc) * final_terms['perc_loss']
            + float(args.lambda_tv) * final_terms['tv_loss']
        )
        final_view[unresolved] = final_view_all[unresolved]
        final_metrics['cls_loss'][unresolved] = final_terms['cls_loss'][unresolved]
        final_metrics['perc_loss'][unresolved] = final_terms['perc_loss'][unresolved]
        final_metrics['tv_loss'][unresolved] = final_terms['tv_loss'][unresolved]
        final_metrics['target_prob'][unresolved] = final_terms['target_prob'][unresolved]
        final_metrics['joint_loss'][unresolved] = final_joint_loss[unresolved]

    # Backfill the very last step's "next preview" using final_view (post all
    # updates). For early-stopped samples we already filled x_view_next in the
    # flipped branch above; for active samples it currently equals x_view_curr
    # of a non-existent next step, so we use the resolved final view.
    if debug_steps is not None:
        final_view_cpu = final_view.detach().cpu()
        for sample_idx in range(batch_size):
            steps = debug_steps[sample_idx]
            if steps and 'x_view_next' not in steps[-1]:
                steps[-1]['x_view_next'] = final_view_cpu[sample_idx]

    return z_work, final_view.detach(), final_metrics, mask_state, mask_source, mask_hard_union, debug_steps


def joint_guided_decode(
    pmf_model,
    perceptual_model,
    classifier_bundle,
    x_orig: torch.Tensor,
    y_source: torch.Tensor,
    y_target: torch.Tensor,
    mask_bundle: dict[str, torch.Tensor],
    t0: float,
    eps: torch.Tensor,
    args,
):
    base_model = getattr(pmf_model.model, 'module', pmf_model.model)
    null_class = pmf_model.config.num_classes - 1
    z_start = add_noise(x_orig, t0=t0, eps=eps)

    if args.solver_steps == 1:
        z_guided, x_final, metrics, final_mask_bundle, _, _, debug_steps = refine_state_with_joint_guidance(
            base_model=base_model,
            perceptual_model=perceptual_model,
            classifier_bundle=classifier_bundle,
            z_curr=z_start,
            x_orig=x_orig,
            y_source=y_source,
            y_target=y_target,
            mask_bundle=mask_bundle,
            t_scalar=t0,
            eps=eps,
            null_class=null_class,
            args=args,
        )
        return z_start, x_final, final_mask_bundle, metrics, debug_steps

    eps_t = 1e-4
    dtype = z_start.dtype
    device = z_start.device
    full_schedule = pmf_model._build_time_schedule(args.solver_steps, device=device, dtype=dtype, schedule=args.schedule)
    t_schedule = full_schedule * float(t0)

    mask_state = _clone_mask_bundle(mask_bundle)
    mask_source = x_orig.detach().clone()
    # Seed the running union from the initial hard mask; refine will keep
    # extending it and we reuse it for the inter-solver-step reset below.
    mask_hard_union = mask_state['mask_hard'].detach().clone()
    z_curr = replace_background_with_reference(
        z_start,
        x_orig,
        mask_hard_union.to(dtype=z_start.dtype),
        t0,
        eps,
    )
    last_metrics = None
    last_view = x_orig.detach().clone()
    all_debug_steps = [[] for _ in range(z_start.shape[0])] if getattr(args, 'save_debug_steps', False) else None
    for solver_idx in range(args.solver_steps):
        t_scalar = float(t_schedule[solver_idx].item())
        r_scalar = float(t_schedule[solver_idx + 1].item())
        z_guided, last_view, last_metrics, mask_state, mask_source, mask_hard_union, step_debug_steps = refine_state_with_joint_guidance(
            base_model=base_model,
            perceptual_model=perceptual_model,
            classifier_bundle=classifier_bundle,
            z_curr=z_curr,
            x_orig=x_orig,
            y_source=y_source,
            y_target=y_target,
            mask_bundle=mask_state,
            t_scalar=t_scalar,
            eps=eps,
            null_class=null_class,
            args=args,
            mask_source=mask_source,
            mask_hard_union=mask_hard_union,
        )

        if all_debug_steps is not None and step_debug_steps is not None:
            for sample_idx, sample_steps in enumerate(step_debug_steps):
                for step_info in sample_steps:
                    adjusted = dict(step_info)
                    adjusted['step'] = solver_idx * args.guidance_inner_steps + int(step_info['step'])
                    all_debug_steps[sample_idx].append(adjusted)

        with torch.no_grad():
            x_pred_core = pmf_predict_step(base_model, z_guided, y_target, t_scalar, r_scalar, null_class, args.cfg_scale)
            t = torch.full((z_curr.shape[0],), t_scalar, device=device, dtype=dtype)
            r = torch.full((z_curr.shape[0],), r_scalar, device=device, dtype=dtype)
            t_b = torch.clamp(t, min=eps_t).view(-1, 1, 1, 1)
            dt_b = (t - r).view(-1, 1, 1, 1)
            u = (z_guided - x_pred_core) / t_b
            z_next = z_guided - dt_b * u
            z_curr = replace_background_with_reference(
                z_next,
                x_orig,
                mask_hard_union.to(dtype=z_next.dtype),
                r_scalar,
                eps,
            )

    x_final = last_view
    return z_start, x_final, mask_state, last_metrics, all_debug_steps


__all__ = [
    'VGGFeaturePerceptualLoss',
    'classifier_target_prob',
    'joint_guided_decode',
    'load_pmf_model',
]
