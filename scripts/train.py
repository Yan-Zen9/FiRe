import torch
import os
import shutil
import glob
import logging
import math
import time
import random
import argparse
import re

import numpy as np
from accelerate import Accelerator
from tqdm import tqdm

from pmf.config import get_config
from pmf.dit import DiT
from pmf.pixel_mean_flow import PixelMeanFlow
from pmf.optimizer import configure_optimizers, CombinedOptimizer
from pmf.dataset import get_loader

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from timm.utils import ModelEmaV2


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def fast_forward_scheduler(sched, global_step):
    sched.last_epoch  = global_step - 1
    sched._step_count = global_step
    sched.step()


@torch.no_grad()
def sample_with_dit(dit_model, z, y, num_classes, cfg_scale=1.0, cfg_interval=None):
    """One-step sampling using a DiT model that supports forward_with_aux()."""
    b = z.shape[0]
    device = z.device
    t = torch.ones(b, device=device)
    r = torch.zeros(b, device=device)
    y_null = torch.full_like(y, num_classes - 1)

    if cfg_scale != 1.0:
        z_in = torch.cat([z, z], dim=0)
        t_in = torch.cat([t, t], dim=0)
        r_in = torch.cat([r, r], dim=0)
        y_in = torch.cat([y, y_null], dim=0)
        w_in = torch.full((2 * b,), float(cfg_scale), device=device)
        cfg_interval_in = (
            torch.cat([cfg_interval, cfg_interval], dim=0)
            if cfg_interval is not None else None
        )
        x_pred = dit_model.forward_with_aux(
            z_in, t_in, r_in, y_in, w=w_in, cfg_interval=cfg_interval_in
        )
        x_cond, x_uncond = x_pred.chunk(2, dim=0)
        return x_uncond + cfg_scale * (x_cond - x_uncond)

    return dit_model.forward_with_aux(z, t, r, y, w=None, cfg_interval=cfg_interval)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------

def _extract_step_id(path: str):
    """Extract numeric step id from a checkpoint filename, if present."""
    m = re.search(r"step_(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None


def _group_ckpts_by_step(paths):
    """Group checkpoint paths by step id."""
    grouped = {}
    for p in paths:
        step = _extract_step_id(p)
        if step is None:
            continue
        grouped.setdefault(step, []).append(p)
    # Keep deterministic ordering: newest first in each step group
    for step in grouped:
        grouped[step].sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return grouped


def cleanup_paired_checkpoints(checkpoint_dir, ema_decays, keep_last_steps=2):
    """
    Keep only paired checkpoints by step:
      - one raw pmf-step checkpoint per kept step
      - one EMA checkpoint per decay per kept step
    Any orphan / duplicate checkpoint files are removed.
    """
    keep_last_steps = max(1, int(keep_last_steps))

    raw_paths = glob.glob(os.path.join(checkpoint_dir, "pmf-step-step_*.pt"))
    raw_by_step = _group_ckpts_by_step(raw_paths)

    ema_by_decay = {}
    for d in ema_decays:
        pattern = os.path.join(checkpoint_dir, f"ema_{d}_step_*.pt")
        ema_by_decay[d] = _group_ckpts_by_step(glob.glob(pattern))

    if len(raw_by_step) == 0:
        return

    # A step is "complete" only if raw + all ema decays exist.
    complete_steps = []
    for s in sorted(raw_by_step.keys()):
        if all(s in ema_by_decay[d] for d in ema_decays):
            complete_steps.append(s)

    if not complete_steps:
        return

    keep_steps = set(complete_steps[-keep_last_steps:])

    # Clean raw checkpoints: only keep latest file for kept steps.
    for s, paths in raw_by_step.items():
        if s in keep_steps:
            for p in paths[1:]:
                if os.path.exists(p):
                    os.remove(p)
        else:
            for p in paths:
                if os.path.exists(p):
                    os.remove(p)

    # Clean EMA checkpoints for each decay similarly.
    for d in ema_decays:
        for s, paths in ema_by_decay[d].items():
            if s in keep_steps:
                for p in paths[1:]:
                    if os.path.exists(p):
                        os.remove(p)
            else:
                for p in paths:
                    if os.path.exists(p):
                        os.remove(p)


# ---------------------------------------------------------------------------
# Checkpoint manager
# ---------------------------------------------------------------------------

class CheckpointManager:
    def __init__(self, config, accelerator, keep_last=3, keep_best=1):
        self.config = config
        self.accelerator = accelerator
        self.keep_last = keep_last
        self.keep_best = keep_best
        self.best_loss = float('inf')
        self.best_checkpoints = []
        self.recent_checkpoints = []

    def save(self, pmf_model, step, loss=None):
        filename = f"pmf-step-{step}"
        if loss is not None:
            filename += f"-loss-{loss:.4f}"
        filename += ".pt"

        save_path = os.path.join(self.config.checkpoint_dir, filename)
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)

        unwrapped_state = self.accelerator.unwrap_model(pmf_model).state_dict()
        self.accelerator.save(unwrapped_state, save_path)

        self.recent_checkpoints.append(save_path)
        if len(self.recent_checkpoints) > self.keep_last:
            to_remove = self.recent_checkpoints.pop(0)
            is_best = any(to_remove == p for _, p in self.best_checkpoints)
            if not is_best and os.path.exists(to_remove):
                os.remove(to_remove)

        if loss is not None and loss < self.best_loss:
            self.best_checkpoints.append((loss, save_path))
            self.best_checkpoints.sort(key=lambda x: x[0])
            if len(self.best_checkpoints) > self.keep_best:
                _, path_to_remove = self.best_checkpoints.pop(-1)
                is_recent = path_to_remove in self.recent_checkpoints
                if not is_recent and os.path.exists(path_to_remove):
                    os.remove(path_to_remove)
            self.best_loss = self.best_checkpoints[0][0]


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(config_path=None, resume_path=None):
    config = get_config(config_path)

    # --- Gradient accumulation steps ---
    # WORLD_SIZE 优先取自分布式环境变量（torchrun / Slurm），否则默认为 1
    world_size_env = os.environ.get("WORLD_SIZE") or os.environ.get("SLURM_NTASKS")
    try:
        num_processes = int(world_size_env) if world_size_env is not None else 1
    except ValueError:
        num_processes = 1
    micro     = getattr(config, "micro_batch_size", None)
    global_bs = getattr(config, "global_batch_size", None)
    if global_bs is not None and micro is not None and micro > 0:
        computed_accum = max(1, math.ceil(global_bs / (micro * num_processes)))
        ga = getattr(config, "gradient_accumulation_steps", None)
        # YAML 常用 0 表示「自动」；若 global_bs 正好等于 micro×world，computed_accum==1，
        # 也必须写入 1，否则 ga 仍为 0 → Accelerator 除零。
        if ga is None or ga == 0:
            config.gradient_accumulation_steps = computed_accum
        elif ga == 1 and computed_accum > 1:
            config.gradient_accumulation_steps = computed_accum
        effective = micro * num_processes * config.gradient_accumulation_steps
        if effective != global_bs:
            logger.warning(
                f"Batch size mismatch: micro({micro}) × world({num_processes}) × "
                f"accum({config.gradient_accumulation_steps}) = {effective} "
                f"!= global_batch_size({global_bs})"
            )

    from accelerate import DistributedDataParallelKwargs
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        kwargs_handlers=[ddp_kwargs],
        mixed_precision=getattr(config, "mixed_precision", "bf16"),
        gradient_accumulation_steps=getattr(config, "gradient_accumulation_steps", 1),
    )
    device = accelerator.device

    # --- Logging setup ---
    writer = None
    if accelerator.is_local_main_process:
        os.makedirs(config.log_dir, exist_ok=True)
        if SummaryWriter is not None:
            writer = SummaryWriter(log_dir=config.log_dir)
        if HAS_WANDB:
            wandb_project  = getattr(config, 'wandb_project', 'pMF')
            wandb_run_name = getattr(config, 'wandb_run_name', None)
            wandb.init(
                project=wandb_project,
                name=wandb_run_name,
                config=vars(config) if hasattr(config, '__dict__') else {},
                dir=config.log_dir,
            )
            logger.info(f"wandb initialized: project={wandb_project}, run={wandb.run.name}")

    # --- Model ---
    # NOTE: bottleneck_dim, aux_depth, aux_mid_channels are new parameters
    # added to align with pMF Table 8 (bottleneck) and JiT paper (BottleneckPatchEmbed).
    # They must be read from config and passed explicitly here.
    model = DiT(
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
        # --- New parameters (were missing before) ---
        bottleneck_dim=getattr(config, 'bottleneck_dim', 128),
        aux_depth=getattr(config, 'aux_depth', 8),
        aux_mid_channels=getattr(config, 'aux_mid_channels', 128),
    )

    pmf_model = PixelMeanFlow(model, config)

    # --- Optimizer ---
    optimizers_list = configure_optimizers(model, config)

    # --- Dataset ---
    train_loader = get_loader(config, train=True)
    val_loader   = get_loader(config, train=False)

    # --- Prepare with Accelerate ---
    pmf_model, *optimizers_list, train_loader, val_loader = accelerator.prepare(
        pmf_model, *optimizers_list, train_loader, val_loader
    )

    optimizer = CombinedOptimizer(optimizers_list)

    # --- Checkpoint manager ---
    if accelerator.is_local_main_process:
        ckpt_manager = CheckpointManager(config, accelerator, keep_last=3, keep_best=1)

    # --- Random seed ---
    if getattr(config, 'seed', None) is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        logger.info(f"Random seed set to {config.seed}")

    # --- EMA ---
    ema_decays = getattr(config, "ema_decays", [0.9999])
    if not isinstance(ema_decays, (list, tuple)) or len(ema_decays) == 0:
        raise ValueError("ema_decays must be a non-empty list.")
    ema_models = []
    for d in ema_decays:
        ema_m = ModelEmaV2(accelerator.unwrap_model(pmf_model).model, decay=float(d))
        ema_m.to(device)
        ema_models.append(ema_m)
    logger.info(f"Initialized EMA decays: {ema_decays}")

    # --- LR scheduler ---
    grad_accum      = getattr(config, 'gradient_accumulation_steps', 1)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps     = steps_per_epoch * config.num_epochs
    warmup_ratio    = getattr(config, "warmup_ratio", 0.03)
    warmup_steps    = getattr(config, "warmup_steps",
                              int(total_steps * warmup_ratio))
    logger.info(f"Total steps: {total_steps}, "
                f"Warmup steps: {warmup_steps} (ratio={warmup_ratio})")

    schedulers = []
    for opt in optimizers_list:
        sched = get_cosine_schedule_with_warmup(
            opt,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        schedulers.append(sched)

    # --- Training constants ---
    global_step  = 0
    start_epoch  = 0
    log_every    = getattr(config, 'log_every_steps',    100)
    save_every   = getattr(config, 'save_every_steps',  20000)
    sample_every = getattr(config, 'sample_every_steps', 5000)
    grad_clip    = getattr(config, 'grad_clip', 1.0)
    train_start  = time.time()
    running_loss = 0.0

    # =========================================================================
    # Resume from checkpoint
    # =========================================================================
    if resume_path is not None and os.path.isfile(resume_path):
        logger.info(f"Resuming from checkpoint: {resume_path}")
        ckpt_state = torch.load(resume_path, map_location="cpu")
        accelerator.unwrap_model(pmf_model).load_state_dict(ckpt_state, strict=False)
        logger.info("Model weights loaded.")

        m = re.search(r'step_(\d+)', os.path.basename(resume_path))
        if m:
            global_step = int(m.group(1))
            logger.info(f"Resumed global_step = {global_step}")
        else:
            logger.warning(
                "Could not parse step from checkpoint filename. Starting from step 0.")

        if global_step > 0:
            for sched in schedulers:
                fast_forward_scheduler(sched, global_step)
            logger.info(
                f"LR schedulers fast-forwarded to step {global_step}. "
                f"Current LR: {optimizers_list[0].param_groups[0]['lr']:.2e}")

        if steps_per_epoch > 0:
            start_epoch = global_step // steps_per_epoch
            logger.info(f"Skipping to epoch {start_epoch}")

        ckpt_dir = os.path.dirname(resume_path)
        for d, ema_m in zip(ema_decays, ema_models):
            ema_pattern = os.path.join(ckpt_dir, f"ema_{d}_step_{global_step}.pt")
            if os.path.isfile(ema_pattern):
                ema_state = torch.load(ema_pattern, map_location="cpu")
                ema_m.module.load_state_dict(ema_state)
                logger.info(f"EMA (decay={d}) weights loaded from {ema_pattern}")
            else:
                logger.warning(
                    f"EMA file not found: {ema_pattern}. Using freshly initialized EMA.")

        del ckpt_state
        torch.cuda.empty_cache()

    # =========================================================================
    # Training loop
    # =========================================================================

    # --- Two-phase sampling schedule ---
    # This project uses a CF-oriented fine-tuning schedule rather than the
    # original paper defaults:
    # Phase 1 (epoch < phase_switch):
    #   keep the sampling distribution centered near higher noise (loc≈0.8)
    #   and keep perceptual supervision active up to t<=0.8.
    #   -> strengthens the region we actually use most during CF generation.
    #
    # Phase 2 (epoch >= phase_switch):
    #   still favors moderately high noise (loc≈0.4) instead of switching to a
    #   fully symmetric distribution, and keeps perceptual supervision active
    #   up to t<=0.7.
    #   -> retains broader coverage without drifting too far from the CF regime.
    #
    # The switch is logged once so it is visible in training logs.
    _phase_logged = (start_epoch >= getattr(config, 'phase_switch', 170))

    for epoch in range(start_epoch, config.num_epochs):
        # --- Phase switch ---
        phase_switch = getattr(config, 'phase_switch', 170)
        if epoch < phase_switch:
            config.logit_normal_loc  = getattr(config, 'phase1_loc',       0.8)
            config.perc_threshold    = getattr(config, 'phase1_threshold',  0.8)
        else:
            config.logit_normal_loc  = getattr(config, 'phase2_loc',       0.4)
            config.perc_threshold    = getattr(config, 'phase2_threshold',  0.7)
            if not _phase_logged and accelerator.is_local_main_process:
                logger.info(
                    f"[Phase switch] Epoch {epoch}: "
                    f"logit_normal_loc → {config.logit_normal_loc}, "
                    f"perc_threshold → {config.perc_threshold}"
                )
                _phase_logged = True

        pmf_model.train()
        progress_bar = tqdm(train_loader,
                            disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Epoch {epoch}/{config.num_epochs}")

        epoch_loss_sum = 0.0
        num_batches    = 0

        for x, y in progress_bar:
            step_start = time.time()

            with accelerator.accumulate(pmf_model):
                accelerator.unwrap_model(pmf_model).current_step = global_step
                loss, loss_dict = pmf_model(x, y)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(pmf_model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                for sched in schedulers:
                    sched.step()
                for ema_m in ema_models:
                    ema_m.update(accelerator.unwrap_model(pmf_model).model)

                global_step    += 1
                step_time       = time.time() - step_start
                running_loss    = loss.item()
                epoch_loss_sum += running_loss
                num_batches    += 1

                progress_bar.set_postfix(
                    loss=f"{running_loss:.4f}",
                    step=global_step,
                    s_per_step=f"{step_time:.2f}",
                )

                # ----- Logging -----
                if accelerator.is_local_main_process and global_step % log_every == 0:
                    current_lr = optimizers_list[0].param_groups[0]['lr']
                    elapsed    = time.time() - train_start
                    eta_s      = (elapsed / global_step) * (total_steps - global_step)
                    logger.info(
                        f"Step {global_step}/{total_steps} | "
                        f"Loss: {running_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"{step_time:.2f}s/step | "
                        f"ETA: {eta_s/3600:.1f}h"
                    )
                    if writer is not None:
                        for k, v in loss_dict.items():
                            writer.add_scalar(f"train/{k}", v, global_step)
                        writer.add_scalar("train/lr",    current_lr, global_step)
                        writer.add_scalar("train/epoch", epoch,      global_step)
                    if HAS_WANDB:
                        wandb_log = {f"train/{k}": v for k, v in loss_dict.items()}
                        wandb_log.update({
                            "train/lr":        current_lr,
                            "train/epoch":     epoch,
                            "train/step_time": step_time,
                        })
                        if torch.cuda.is_available():
                            wandb_log["train/gpu_peak_gb"] = (
                                torch.cuda.max_memory_allocated() / 1e9)
                            torch.cuda.reset_peak_memory_stats()
                        wandb.log(wandb_log, step=global_step)

                # ----- Sampling -----
                if accelerator.is_local_main_process and global_step % sample_every == 0:
                    unwrapped = accelerator.unwrap_model(pmf_model)
                    unwrapped.eval()
                    try:
                        with torch.no_grad():
                            z        = torch.randn(4, config.in_channels,
                                                   config.image_size, config.image_size,
                                                   device=device)
                            y_sample = torch.randint(0, config.num_classes - 1,
                                                     (4,), device=device)
                            cfg_scale = 4.0 if getattr(config, 'cfg_training', False) else 1.0
                            use_ema_for_sample = bool(getattr(config, 'sample_with_ema', True))
                            sample_model = ema_models[0].module if (use_ema_for_sample and len(ema_models) > 0) else unwrapped.model
                            sample_model.eval()
                            samples = sample_with_dit(
                                sample_model,
                                z,
                                y_sample,
                                num_classes=config.num_classes,
                                cfg_scale=cfg_scale,
                                cfg_interval=None,
                            )
                            samples   = ((samples + 1) / 2).clamp(0, 1)

                        os.makedirs(config.output_dir, exist_ok=True)
                        save_path = os.path.join(config.output_dir,
                                                 f"sample_step_{global_step}.png")
                        from torchvision.utils import save_image
                        save_image(samples, save_path)
                        if writer is not None:
                            writer.add_images("train/samples", samples, global_step)
                        if HAS_WANDB:
                            wandb.log({"train/samples": [wandb.Image(save_path)]},
                                      step=global_step)
                    finally:
                        unwrapped.train()

                # ----- Checkpoint -----
                if accelerator.is_local_main_process and global_step % save_every == 0:
                    ckpt_manager.save(pmf_model, f"step_{global_step}",
                                      loss=running_loss)
                    for d, ema_m in zip(ema_decays, ema_models):
                        ema_path = os.path.join(
                            config.checkpoint_dir,
                            f"ema_{d}_step_{global_step}.pt")
                        torch.save(ema_m.module.state_dict(), ema_path)
                    if getattr(config, "checkpoint_cleanup", False):
                        keep_last_steps = getattr(config, "checkpoint_keep_last", 2)
                        cleanup_paired_checkpoints(
                            checkpoint_dir=config.checkpoint_dir,
                            ema_decays=ema_decays,
                            keep_last_steps=keep_last_steps,
                        )
                    logger.info(f"Checkpoint saved at step {global_step}")

        # End of epoch
        if accelerator.is_local_main_process and num_batches > 0:
            epoch_avg = epoch_loss_sum / num_batches
            if writer is not None:
                writer.add_scalar("train/epoch_avg_loss", epoch_avg, global_step)
            if HAS_WANDB:
                wandb.log({"train/epoch_avg_loss": epoch_avg}, step=global_step)

    # =========================================================================
    # Finalize
    # =========================================================================
    total_time = time.time() - train_start
    if accelerator.is_local_main_process:
        logger.info(f"Training complete! "
                    f"Total time: {total_time/3600:.2f}h  |  "
                    f"Total steps: {global_step}")
        ckpt_manager.save(pmf_model, "final", loss=running_loss)
        if writer is not None:
            writer.close()
        if HAS_WANDB:
            wandb.finish()


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    train(args.config, resume_path=args.resume)