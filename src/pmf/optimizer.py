"""
optimizer.py — Muon + AdamW optimizer configuration for pMF.

Fixes vs original:
  FIX 1 — CombinedOptimizer.param_groups property added.
           Accelerate's clip_grad_norm_ and any LR scheduler that wraps
           CombinedOptimizer directly need this attribute.

  FIX 2 — Weight decay separation in AdamW param groups.
           bias, LayerNorm/BatchNorm weight/bias, and embedding weights
           should NOT have weight decay.  Applying wd to these parameters
           hurts training and is the conventional PyTorch best practice
           (e.g., GPT-2, DiT reference implementations).
"""

import warnings
import torch
import torch.optim as optim


# ---------------------------------------------------------------------------
# Muon
# ---------------------------------------------------------------------------

def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """
    Newton-Schulz iteration to compute the zeroth power (sign) of G.
    Approximates orthogonalization.  Input must be 2-D.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= (X.norm() + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X


class Muon(optim.Optimizer):
    """
    Muon — MomentUm Orthogonalized by Newton-Schulz.
    https://kellerjordan.github.io/posts/muon/

    Only accepts 2-D parameters (weight matrices of linear/conv layers).
    All other parameters should be handled by a separate AdamW.
    """
    def __init__(self, params, lr=0.02, momentum=0.95,
                 nesterov=True, ns_steps=5):
        defaults = dict(lr=lr, momentum=momentum,
                        nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr        = group['lr']
            momentum  = group['momentum']
            nesterov  = group['nesterov']
            ns_steps  = group['ns_steps']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.ndim != 2:
                    warnings.warn(
                        f"Muon received a non-2D parameter with shape "
                        f"{grad.shape}. Skipping — move it to AdamW.",
                        stacklevel=2,
                    )
                    continue

                state = self.state[p]
                if len(state) == 0:
                    # Keep momentum buffer in fp32 regardless of param dtype
                    # to avoid precision loss accumulating over thousands of steps
                    state['momentum_buffer'] = torch.zeros_like(
                        grad, dtype=torch.float32)

                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(grad.float())

                g = (grad.float() + momentum * buf) if nesterov else buf

                update = zeropower_via_newtonschulz5(g, steps=ns_steps)

                # Learning-rate scaling: gamma = 0.2 * lr * sqrt(max(A, B))
                # (from Muon blog post — built-in muP-style scaling)
                A, B = p.size()
                scale = 0.2 * lr * max(A, B) ** 0.5

                p.data.add_(update.to(p.dtype), alpha=-scale)

        return loss


# ---------------------------------------------------------------------------
# Parameter grouping helpers
# ---------------------------------------------------------------------------

def _no_weight_decay(name: str, param: torch.Tensor) -> bool:
    """Return True if this parameter should NOT have weight decay."""
    # Convention used by most transformer implementations:
    # - All 1-D tensors (bias, LayerNorm scale/shift) → no wd
    # - Embedding tables → no wd
    if param.ndim <= 1:
        return True
    if any(kw in name for kw in ('bias', 'norm', 'embed', 'pos_embed')):
        return True
    return False


# ---------------------------------------------------------------------------
# configure_optimizers
# ---------------------------------------------------------------------------

def configure_optimizers(model, config):
    """
    Split parameters and build optimizer(s).

    use_muon=True  → Muon for 2-D hidden weights + AdamW for the rest
    use_muon=False → single AdamW for all parameters

    In both cases, bias / LayerNorm / embedding params get weight_decay=0.
    """
    use_muon = getattr(config, 'use_muon', False)

    weight_decay = getattr(config, 'weight_decay', 0.01)
    adam_lr      = config.adam_lr
    adam_beta1   = config.adam_beta1
    adam_beta2   = config.adam_beta2   # should be 0.999 (fixed in config)

    if use_muon:
        muon_params  = []
        wd_params    = []   # AdamW with weight decay
        no_wd_params = []   # AdamW without weight decay

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # 2-D weight matrices that are NOT embeddings or heads → Muon
            is_hidden = (
                p.ndim == 2
                and 'embed' not in name
                and 'head'  not in name
            )
            if is_hidden:
                muon_params.append(p)
            elif _no_weight_decay(name, p):
                no_wd_params.append(p)
            else:
                wd_params.append(p)

        muon_lr       = getattr(config, 'muon_lr',       0.005)
        muon_momentum = getattr(config, 'muon_momentum', 0.95)

        optimizer_muon  = Muon(muon_params,
                               lr=muon_lr, momentum=muon_momentum)
        optimizer_adamw = optim.AdamW(
            [
                {'params': wd_params,    'weight_decay': weight_decay},
                {'params': no_wd_params, 'weight_decay': 0.0},
            ],
            lr=adam_lr,
            betas=(adam_beta1, adam_beta2),
        )
        return [optimizer_muon, optimizer_adamw]

    else:
        # Pure AdamW — still split wd / no-wd groups
        wd_params    = []
        no_wd_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if _no_weight_decay(name, p):
                no_wd_params.append(p)
            else:
                wd_params.append(p)

        optimizer = optim.AdamW(
            [
                {'params': wd_params,    'weight_decay': weight_decay},
                {'params': no_wd_params, 'weight_decay': 0.0},
            ],
            lr=adam_lr,
            betas=(adam_beta1, adam_beta2),
        )
        return [optimizer]


# ---------------------------------------------------------------------------
# CombinedOptimizer
# ---------------------------------------------------------------------------

class CombinedOptimizer:
    """
    Thin wrapper that forwards step/zero_grad to a list of optimizers.

    FIX: exposes .param_groups so that Accelerate's clip_grad_norm_
         and any LR scheduler that wraps this object can find parameters.
    """
    def __init__(self, optimizers):
        self.optimizers = optimizers

    # ---- required for Accelerate / gradient clipping / schedulers ----
    @property
    def param_groups(self):
        """Flat view of all param_groups across all wrapped optimizers."""
        groups = []
        for opt in self.optimizers:
            groups.extend(opt.param_groups)
        return groups

    # ---- standard optimizer interface ----
    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, state_dicts):
        for opt, state in zip(self.optimizers, state_dicts):
            opt.load_state_dict(state)