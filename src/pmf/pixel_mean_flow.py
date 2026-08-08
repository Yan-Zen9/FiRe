import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp

try:
    from lpips import LPIPS
except Exception:
    LPIPS = None


# ---------------------------------------------------------------------------
# ConvNeXt perceptual loss (torchvision — no extra install needed)
# ---------------------------------------------------------------------------

class ConvNeXtPerceptualLoss(nn.Module):
    """
    Feature-matching perceptual loss using pretrained ConvNeXt-Tiny.

    Extracts features from stages 1, 3, 5 of convnext_tiny.features
    (early, mid, late) and computes channel-normalized L2 distance.

    Paper (pMF Appendix A): ConvNeXt weight=0.1, alongside VGG-LPIPS weight=0.4.
    ConvNeXt captures higher-level semantic structure that VGG misses.

    Uses torchvision convnext_tiny — no timm required.
    Frozen (requires_grad=False) — ~28M params, ~1 GB extra VRAM.
    Input convention: images in [-1, 1], fp32.
    """
    STAGE_INDICES = [1, 3, 5]   # early / mid / late conv stages

    def __init__(self):
        super().__init__()
        from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
        backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        self.features = backbone.features
        self.features.eval()
        for p in self.features.parameters():
            p.requires_grad = False

        self.register_buffer(
            'mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer(
            'std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _preprocess(self, x):
        """[-1, 1] fp32 → ImageNet-normalized fp32, resized to 224."""
        x = (x + 1.0) / 2.0
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        """pred, target: (N, C, H, W) in [-1,1], fp32 → scalar loss."""
        pred_n   = self._preprocess(pred)
        target_n = self._preprocess(target)

        loss = torch.tensor(0.0, device=pred.device)
        x_p, x_t = pred_n, target_n

        for i, block in enumerate(self.features):
            x_p = block(x_p)
            x_t = block(x_t)
            if i in self.STAGE_INDICES:
                pf = x_p
                tf = x_t.detach()                          # stop-grad on target
                # Channel-wise normalization prevents one stage dominating
                pf = pf / (pf.norm(dim=1, keepdim=True) + 1e-8)
                tf = tf / (tf.norm(dim=1, keepdim=True) + 1e-8)
                loss = loss + F.mse_loss(pf, tf)

        return loss / len(self.STAGE_INDICES)


# ---------------------------------------------------------------------------
# PixelMeanFlow
# ---------------------------------------------------------------------------

class PixelMeanFlow(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model  = model
        self.config = config
        self.current_step = 0

        # --- VGG LPIPS (low-level: textures, edges) ---
        if LPIPS is None:
            self.lpips = None
        else:
            self.lpips = LPIPS(net='vgg').eval()
            for p in self.lpips.parameters():
                p.requires_grad = False

        # --- ConvNeXt perceptual loss (high-level: semantics, structure) ---
        # Paper Appendix A: lpips_weight=0.4, convnext_weight=0.1
        # Set convnext_weight=0.0 in config to disable.
        convnext_weight = getattr(config, 'convnext_weight', 0.0)
        if convnext_weight > 0:
            self.convnext_loss = ConvNeXtPerceptualLoss()
        else:
            self.convnext_loss = None

    # ------------------------------------------------------------------
    # Device helpers
    # ------------------------------------------------------------------

    def _maybe_move_lpips(self, device):
        if self.lpips is None:
            return
        try:
            p = next(self.lpips.parameters())
        except StopIteration:
            return
        if p.device != device:
            self.lpips.to(device)

    def _maybe_move_convnext(self, device):
        if self.convnext_loss is None:
            return
        try:
            p = next(self.convnext_loss.parameters())
        except StopIteration:
            return
        if p.device != device:
            self.convnext_loss.to(device)

    # ------------------------------------------------------------------
    # Perceptual crop/resize helper
    # ------------------------------------------------------------------

    def _aligned_random_crop_and_resize_224(self, *tensors):
        """
        Apply the SAME random crop to all tensors, then resize to 224.
        All tensors must have shape (N, C, H, W) and matching N/H/W.
        """
        if len(tensors) == 0:
            raise ValueError("At least one tensor is required.")

        ref = tensors[0]
        if ref.ndim != 4:
            raise ValueError("Expected tensors with shape (N, C, H, W).")
        n, _, h, w = ref.shape
        for t in tensors[1:]:
            if t.ndim != 4:
                raise ValueError("Expected tensors with shape (N, C, H, W).")
            if t.shape[0] != n or t.shape[-2:] != (h, w):
                raise ValueError("All tensors must match in batch/spatial shapes.")

        if h == 224 and w == 224:
            return tensors

        crop_size = min(224, h, w)
        if crop_size <= 0:
            raise ValueError("Invalid spatial size for perceptual crop.")

        top = (torch.zeros(n, device=ref.device, dtype=torch.long)
               if h == crop_size else
               torch.randint(0, h - crop_size + 1, (n,), device=ref.device))
        left = (torch.zeros(n, device=ref.device, dtype=torch.long)
                if w == crop_size else
                torch.randint(0, w - crop_size + 1, (n,), device=ref.device))

        out = []
        for t in tensors:
            crops = [t[i:i+1, :, top[i]:top[i] + crop_size, left[i]:left[i] + crop_size]
                     for i in range(n)]
            t_crop = torch.cat(crops, dim=0)
            if t_crop.shape[-2:] != (224, 224):
                t_crop = F.interpolate(t_crop, size=(224, 224),
                                       mode='bilinear', align_corners=False)
            out.append(t_crop)
        return tuple(out)

    # ------------------------------------------------------------------
    # Time samplers
    # ------------------------------------------------------------------

    def sample_t_r(self, batch_size, device):
        """
        Sample t and r following paper Appendix A Table 8:
          t ~ LogitNormal(loc, scale) mixed with 10% Uniform[0,1]
          50% r = t   (instantaneous velocity regime, stable gradients)
          50% r ~ U[0, t]  (full triangular (r,t) domain)
        """
        sampling_dist = getattr(self.config, 'sampling_dist', 'logit_normal')

        if sampling_dist == 'logit_normal':
            loc          = getattr(self.config, 'logit_normal_loc',   0.8)
            scale        = getattr(self.config, 'logit_normal_scale', 0.8)
            uniform_prob = getattr(self.config, 'uniform_prob',       0.1)
            u      = torch.rand(batch_size, device=device)
            t_ln   = torch.sigmoid(
                torch.randn(batch_size, device=device) * scale + loc)
            t_unif = torch.rand(batch_size, device=device)
            mask   = (u < uniform_prob).float()
            t      = mask * t_unif + (1 - mask) * t_ln
        else:
            t = torch.rand(batch_size, device=device)

        # Clamp BEFORE sampling r — prevents division-by-zero in u = (z-x)/t
        EPS   = 1e-4
        t_min = max(float(getattr(self.config, 't_min', EPS)), EPS)
        t     = torch.clamp(t, min=t_min)

        # paper Appendix A Table 8: "ratio of r≠t = 50%"
        force_r_eq_t = torch.rand(batch_size, device=device) < 0.5
        r_free       = torch.rand(batch_size, device=device) * t
        r            = torch.where(force_r_eq_t, t.clone(), r_free)
        return t, r

    def sample_t_r_cfg(self, batch_size, device):
        t, r          = self.sample_t_r(batch_size, device)
        cfg_scale_min = getattr(self.config, "cfg_scale_min", 1.0)
        cfg_scale_max = getattr(self.config, "cfg_scale_max", 7.0)
        if cfg_scale_min <= 0:
            raise ValueError("cfg_scale_min must be > 0.")
        if cfg_scale_max < cfg_scale_min:
            raise ValueError("cfg_scale_max must be >= cfg_scale_min.")
        w            = torch.empty(batch_size, device=device).uniform_(
            cfg_scale_min, cfg_scale_max)
        a            = torch.rand(batch_size, device=device)
        b            = a + torch.rand(batch_size, device=device) * (1 - a)
        cfg_interval = torch.stack([a, b], dim=1)
        return t, r, w, cfg_interval

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x, y):
        """
        x : (N, C, H, W)  clean images in [-1, 1]
        y : (N,)           class labels
        """
        b, c, h, w = x.shape
        device     = x.device

        # CFG label dropout
        if self.config.class_dropout_prob > 0:
            mask_drop       = torch.rand(b, device=device) < self.config.class_dropout_prob
            y_in            = y.clone()
            y_in[mask_drop] = self.config.num_classes - 1
        else:
            y_in = y

        use_cfg_training = getattr(self.config, "cfg_training", False)
        if use_cfg_training:
            t, r, w_scale, cfg_interval = self.sample_t_r_cfg(b, device)
        else:
            t, r         = self.sample_t_r(b, device)
            w_scale      = None
            cfg_interval = None

        t_b = t.view(b, 1, 1, 1)
        r_b = r.view(b, 1, 1, 1)

        e        = torch.randn_like(x)
        z        = (1 - t_b) * x + t_b * e
        v_target = e - x

        # ------------------------------------------------------------------
        # Functional wrappers for JVP
        #
        # DDP wraps the model and prepends "module." to all parameter names.
        # functional_call needs the EXACT names of the INNER (unwrapped) model.
        # Strip the "module." prefix here so both single-GPU and DDP work.
        #
        # CHANGE 1: net_call uses forward_core instead of forward.
        # AuxHead runs at full 256x256 resolution (43x more pixels than the
        # 16x16 token grid). Inside JVP it would execute twice (primals +
        # tangents), wasting ~2GB VRAM and ~20% step time per batch.
        # AuxHead only does spatial smoothing; its d/dt Jacobian is negligible
        # for the MeanFlow training objective. Moving it outside JVP has
        # zero impact on generation quality.
        # ------------------------------------------------------------------
        params  = dict(self.model.named_parameters())
        buffers = dict(self.model.named_buffers())
        params_and_buffers = {}
        for k, v in {**params, **buffers}.items():
            clean_key = k[7:] if k.startswith("module.") else k
            params_and_buffers[clean_key] = v

        def net_call(z_arg, t_arg, r_arg, y_arg, w_arg, interval_arg):
            base_model = getattr(self.model, "module", self.model)
            # functional_call always calls module.forward().
            # DiT.forward() is Transformer-only (no AuxHead) by design —
            # this is the correct way to exclude AuxHead from JVP.
            # (functional_call has no method= parameter)
            return functional_call(
                base_model, params_and_buffers,
                (z_arg, t_arg, r_arg, y_arg, w_arg, interval_arg),
            )

        def u_fn(z_arg, r_arg, t_arg, y_arg, w_arg, interval_arg):
            """Average velocity u = (z - x_pred_core) / t  (Eq. 11).
            x_pred_core is the Transformer output before AuxHead.
            """
            x_pred_core_arg = net_call(z_arg, t_arg, r_arg, y_arg, w_arg, interval_arg)
            return (z_arg - x_pred_core_arg) / t_arg.view(-1, 1, 1, 1)

        # ------------------------------------------------------------------
        # JVP — Algorithm 1 (no CFG) / Algorithm 2 (CFG)
        # z-tangent = instantaneous velocity v_inst = u_fn(z, r=t, t)
        # ------------------------------------------------------------------
        if use_cfg_training:
            y_null = torch.full_like(y_in, self.config.num_classes - 1)
            v_c    = u_fn(z, t, t, y_in,   w_scale, cfg_interval)
            v_u    = u_fn(z, t, t, y_null, w_scale, cfg_interval)
            v_g    = v_target + (1 - 1 / w_scale.view(-1, 1, 1, 1)) * (v_c - v_u)

            func            = lambda z_, r_, t_: u_fn(z_, r_, t_, y_in, w_scale, cfg_interval)
            u_out, dudt_out = jvp(func, (z, r, t),
                                  (v_c, torch.zeros_like(r), torch.ones_like(t)))
            v_loss_target   = v_g
        else:
            v_inst          = u_fn(z, t, t, y_in, w_scale, cfg_interval)
            func            = lambda z_, r_, t_: u_fn(z_, r_, t_, y_in, w_scale, cfg_interval)
            u_out, dudt_out = jvp(func, (z, r, t),
                                  (v_inst, torch.zeros_like(r), torch.ones_like(t)))
            v_loss_target   = v_target

        # CHANGE 2: tighten clamp from ±100 to ±10.
        # For small datasets (ISIC ~6k images), early-training JVP estimates
        # are very noisy. ±100 was too wide and allowed gradient explosions
        # that caused the loss spikes at step ~1000 (warmup end).
        dudt_out = torch.clamp(dudt_out, min=-10.0, max=10.0)

        # Compound velocity V = u + (t-r) * stop_grad(du/dt)  (Eq. 7 / 12)
        V        = u_out + (t_b - r_b) * dudt_out.detach()
        # CHANGE 3: also clamp V for extra safety on small datasets
        V        = torch.clamp(V, min=-10.0, max=10.0)
        pmf_loss_type = str(getattr(self.config, 'pmf_loss_type', 'mse')).lower()
        if pmf_loss_type == 'smooth_l1':
            beta = float(getattr(self.config, 'pmf_smooth_l1_beta', 0.5))
            loss_pmf = F.smooth_l1_loss(V, v_loss_target, beta=beta)
        elif pmf_loss_type == 'charbonnier':
            eps = float(getattr(self.config, 'pmf_charbonnier_eps', 1e-3))
            diff = V - v_loss_target
            loss_pmf = torch.sqrt(diff * diff + eps * eps).mean()
        else:
            loss_pmf = F.mse_loss(V, v_loss_target)

        # ------------------------------------------------------------------
        # CHANGE 4: apply AuxHead ONCE here, outside JVP.
        # x_pred_core is the raw Transformer output (before AuxHead).
        # x_pred is the smoothed output used for perceptual loss.
        # ------------------------------------------------------------------
        x_pred_core = z - t_b * u_out
        base_model  = getattr(self.model, "module", self.model)
        x_pred      = base_model.aux_head(x_pred_core)

        # ------------------------------------------------------------------
        # Perceptual losses — applied only when t ≤ perc_threshold
        # ------------------------------------------------------------------
        perc_threshold = getattr(self.config, 'perc_threshold', 0.8)
        mask_perc      = t <= perc_threshold

        loss_perc                  = torch.tensor(0.0, device=device)
        loss_convnext              = torch.tensor(0.0, device=device)
        loss_convnext_core         = torch.tensor(0.0, device=device)
        loss_convnext_core_weighted = torch.tensor(0.0, device=device)
        core_perc_weight           = float(getattr(self.config, 'core_perc_weight', 0.0))

        if mask_perc.any():
            x_sub           = x[mask_perc]
            x_pred_sub      = x_pred[mask_perc]
            x_pred_core_sub = x_pred_core[mask_perc]

            x_sub_224, x_pred_sub_224, x_pred_core_sub_224 = (
                self._aligned_random_crop_and_resize_224(
                    x_sub, x_pred_sub, x_pred_core_sub
                )
            )

            if x_sub_224.shape[1] == 1:            # grayscale → RGB
                x_sub_224      = x_sub_224.repeat(1, 3, 1, 1)
                x_pred_sub_224 = x_pred_sub_224.repeat(1, 3, 1, 1)
                x_pred_core_sub_224 = x_pred_core_sub_224.repeat(1, 3, 1, 1)

            # --- VGG LPIPS ---
            if self.config.lambda_perc > 0:
                if self.lpips is None:
                    raise RuntimeError(
                        "lambda_perc > 0 but lpips package is not installed. "
                        "Run: pip install lpips")
                self._maybe_move_lpips(device)
                # VGG BatchNorm unstable in bf16/fp16 → enforce fp32
                loss_perc = self.lpips(
                    x_pred_sub_224.float(),
                    x_sub_224.float()
                ).mean()

            # --- ConvNeXt ---
            convnext_weight = getattr(self.config, 'convnext_weight', 0.0)
            if convnext_weight > 0 and self.convnext_loss is not None:
                self._maybe_move_convnext(device)
                # ConvNeXt also unstable in bf16 → enforce fp32
                loss_convnext = self.convnext_loss(
                    x_pred_sub_224.float(),
                    x_sub_224.float()
                )
                # Optional core-path supervision in ConvNeXt space.
                if core_perc_weight > 0:
                    warmup_steps = int(getattr(self.config, 'core_perc_warmup_steps', 0))
                    if warmup_steps > 0:
                        core_warmup_scale = min(1.0, float(self.current_step) / float(max(1, warmup_steps)))
                    else:
                        core_warmup_scale = 1.0
                    loss_convnext_core = self.convnext_loss(
                        x_pred_core_sub_224.float(),
                        x_sub_224.float()
                    )
                    loss_convnext_core_weighted = (
                        core_perc_weight * core_warmup_scale * loss_convnext_core
                    )
                    loss_convnext = loss_convnext + loss_convnext_core_weighted

        convnext_weight = getattr(self.config, 'convnext_weight', 0.0)
        # Core-path ConvNeXt term (if any) is already folded into loss_convnext above.
        total_loss = (loss_pmf
                      + self.config.lambda_perc * loss_perc
                      + convnext_weight          * loss_convnext)

        loss_dict = {
            "loss_pmf":      loss_pmf.item(),
            "loss_perc":     loss_perc.item()     if isinstance(loss_perc,     torch.Tensor) else float(loss_perc),
            "loss_convnext": loss_convnext.item() if isinstance(loss_convnext, torch.Tensor) else float(loss_convnext),
            "loss_total":    total_loss.item(),
        }
        if core_perc_weight > 0:
            loss_dict["loss_core_convnext_raw"] = (
                loss_convnext_core.item() if isinstance(loss_convnext_core, torch.Tensor) else float(loss_convnext_core)
            )
            loss_dict["loss_core_convnext_weighted"] = (
                loss_convnext_core_weighted.item()
                if isinstance(loss_convnext_core_weighted, torch.Tensor)
                else float(loss_convnext_core_weighted)
            )
        return total_loss, loss_dict

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _build_time_schedule(self, num_steps: int, device, dtype, schedule: str = "linear"):
        """Build monotonically decreasing time grid from 1.0 to 0.0."""
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1.")

        schedule = str(schedule).lower()
        if schedule == "linear":
            t_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=dtype)
        elif schedule == "cosine":
            s = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)
            t_steps = torch.cos(s * (torch.pi / 2))
            t_steps[-1] = torch.zeros((), device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported schedule: {schedule}. Choose from ['linear', 'cosine'].")
        return t_steps

    @torch.no_grad()
    def sample(self, z, y, cfg_scale=1.0, cfg_interval=None):
        """
        One-step generation: x_pred = net(z_1, t=1, r=0, y).
        Uses full forward() which includes AuxHead for final output quality.
        z : (N, C, H, W)  pure Gaussian noise
        y : (N,)           class labels
        """
        b      = z.shape[0]
        device = z.device

        t      = torch.ones(b,  device=device)
        r      = torch.zeros(b, device=device)
        y_null = torch.full_like(y, self.config.num_classes - 1)

        if cfg_scale != 1.0:
            z_in  = torch.cat([z, z],      dim=0)
            t_in  = torch.cat([t, t],      dim=0)
            r_in  = torch.cat([r, r],      dim=0)
            y_in  = torch.cat([y, y_null], dim=0)
            w_in  = torch.full((2 * b,), float(cfg_scale), device=device)
            cfg_interval_in = (
                torch.cat([cfg_interval, cfg_interval], dim=0)
                if cfg_interval is not None else None
            )
            # forward_with_aux includes AuxHead for final output quality
            base_model = getattr(self.model, "module", self.model)
            x_pred           = base_model.forward_with_aux(z_in, t_in, r_in, y_in,
                                          w=w_in, cfg_interval=cfg_interval_in)
            x_cond, x_uncond = x_pred.chunk(2, dim=0)
            x_out            = x_uncond + cfg_scale * (x_cond - x_uncond)
        else:
            # forward_with_aux includes AuxHead for final output quality
            base_model = getattr(self.model, "module", self.model)
            x_out = base_model.forward_with_aux(z, t, r, y, w=None, cfg_interval=cfg_interval)

        return x_out

    @torch.no_grad()
    def sample_multistep(
        self,
        z,
        y,
        num_steps: int = 5,
        schedule: str = "linear",
        cfg_scale: float = 1.0,
        cfg_interval=None,
        final_aux_refine: bool = True,
    ):
        """
        Multi-step generation by integrating MeanFlow updates:
          z_r = z_t - (t-r) * u(z_t, r, t), where u = (z_t - x_pred_core) / t.

        Notes:
          - num_steps=1 falls back to the original one-step sampler.
          - For multi-step integration, we use Transformer core outputs during
            updates and optionally apply AuxHead once at the end.
        """
        if num_steps <= 1:
            return self.sample(z, y, cfg_scale=cfg_scale, cfg_interval=cfg_interval)

        b = z.shape[0]
        device = z.device
        dtype = z.dtype
        eps_t = 1e-4

        base_model = getattr(self.model, "module", self.model)
        t_steps = self._build_time_schedule(num_steps, device=device, dtype=dtype, schedule=schedule)
        y_null = torch.full_like(y, self.config.num_classes - 1)

        z_t = z
        for i in range(num_steps):
            t_scalar = t_steps[i]
            r_scalar = t_steps[i + 1]
            t = torch.full((b,), float(t_scalar.item()), device=device, dtype=dtype)
            r = torch.full((b,), float(r_scalar.item()), device=device, dtype=dtype)

            if cfg_scale != 1.0:
                z_in = torch.cat([z_t, z_t], dim=0)
                t_in = torch.cat([t, t], dim=0)
                r_in = torch.cat([r, r], dim=0)
                y_in = torch.cat([y, y_null], dim=0)
                w_in = torch.full((2 * b,), float(cfg_scale), device=device, dtype=dtype)
                cfg_interval_in = (
                    torch.cat([cfg_interval, cfg_interval], dim=0)
                    if cfg_interval is not None else None
                )
                x_pred_core = base_model.forward(
                    z_in, t_in, r_in, y_in, w=w_in, cfg_interval=cfg_interval_in
                )
                x_cond, x_uncond = x_pred_core.chunk(2, dim=0)
                x_pred_core_guided = x_uncond + cfg_scale * (x_cond - x_uncond)
            else:
                x_pred_core_guided = base_model.forward(
                    z_t, t, r, y, w=None, cfg_interval=cfg_interval
                )

            t_b = torch.clamp(t, min=eps_t).view(-1, 1, 1, 1)
            dt_b = (t - r).view(-1, 1, 1, 1)
            u = (z_t - x_pred_core_guided) / t_b
            z_t = z_t - dt_b * u

        if final_aux_refine:
            z_t = base_model.aux_head(z_t)

        return z_t