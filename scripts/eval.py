import torch
import os
from tqdm import tqdm
from pmf.config import get_config
from pmf.dit import DiT
from pmf.pixel_mean_flow import PixelMeanFlow
from torchvision.utils import save_image
import argparse
import glob
import re
import subprocess


_IMG_EXTS = (".png", ".jpg", ".jpeg")


def _step_from_checkpoint(path):
    match = re.search(r"_step_(\d+)\.pt$", os.path.basename(path))
    if match:
        return int(match.group(1))
    return -1


def _normalize_checkpoint_paths(args):
    paths = []

    if args.checkpoint is not None:
        paths.append(args.checkpoint)
    if args.checkpoints:
        paths.extend(args.checkpoints)
    if args.checkpoint_glob is not None:
        paths.extend(glob.glob(args.checkpoint_glob))

    # Keep user order while deduplicating.
    dedup = []
    seen = set()
    for p in paths:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            dedup.append(ap)

    if not dedup:
        raise ValueError("No checkpoint provided. Use --checkpoint / --checkpoints / --checkpoint_glob.")

    for p in dedup:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Checkpoint not found: {p}")

    return sorted(dedup, key=lambda p: (_step_from_checkpoint(p), p))


def _dir_has_images(path, recursive=False):
    if not os.path.isdir(path):
        return False

    if recursive:
        for root, _, files in os.walk(path):
            for fn in files:
                if fn.lower().endswith(_IMG_EXTS):
                    return True
        return False

    for fn in os.listdir(path):
        full = os.path.join(path, fn)
        if os.path.isfile(full) and fn.lower().endswith(_IMG_EXTS):
            return True
    return False


def _run_fid(samples_dir, real_dir, gpu_idx, find_deep=False, num_workers=1):
    # Use torch-fidelity Python API directly to avoid CLI flag parsing mismatches.
    try:
        from torch_fidelity import calculate_metrics
        cuda_enabled = torch.cuda.is_available()
        metrics = calculate_metrics(
            input1=samples_dir,
            input2=real_dir,
            cuda=cuda_enabled,
            gpu=gpu_idx,
            fid=True,
            isc=False,
            kid=False,
            ppl=False,
            samples_find_deep=bool(find_deep),
            num_workers=int(num_workers),
            verbose=False,
        )
        fid = metrics.get("frechet_inception_distance", None)
        return {
            "exit_code": 0 if fid is not None else 1,
            "fid": float(fid) if fid is not None else None,
            "raw_output": str(metrics),
            "command": (
                "torch_fidelity.calculate_metrics("
                f"input1='{samples_dir}', input2='{real_dir}', "
                f"samples_find_deep={bool(find_deep)}, num_workers={int(num_workers)})"
            ),
        }
    except Exception as exc:
        # Keep a subprocess fallback for compatibility with unusual environments.
        cmd = [
            "fidelity",
            "--gpu", str(gpu_idx),
            "--fid",
            "--input1", samples_dir,
            "--input2", real_dir,
            "--samples_find_deep", str(bool(find_deep)),
            "--num_workers", str(num_workers),
        ]
        try:
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            output = (proc.stdout or "") + "\n" + (proc.stderr or "")
            patterns = [
                r"frechet_inception_distance:\s*([0-9]*\.?[0-9]+)",
                r"FID:\s*([0-9]*\.?[0-9]+)",
                r"fid:\s*([0-9]*\.?[0-9]+)",
            ]
            fid = None
            for pat in patterns:
                match = re.search(pat, output, re.IGNORECASE)
                if match:
                    fid = float(match.group(1))
                    break
            return {
                "exit_code": proc.returncode,
                "fid": fid,
                "raw_output": f"API mode failed: {exc}\n\nCLI output:\n{output.strip()}",
                "command": " ".join(cmd),
            }
        except Exception as cli_exc:
            return {
                "exit_code": 127,
                "fid": None,
                "raw_output": (
                    "FID failed in both API and CLI mode.\n"
                    f"API error: {exc}\n"
                    f"CLI error: {cli_exc}"
                ),
                "command": "fidelity (fallback)",
            }


def evaluate_single(config, args, checkpoint_path, output_dir, num_steps):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Model
    # Must pass ALL architecture params including the three new ones.
    # Omitting them causes DiT to init with wrong defaults and
    # load_state_dict to silently fail with mismatched keys.
    # ------------------------------------------------------------------
    model = DiT(
        input_size        = config.image_size,
        patch_size        = config.patch_size,
        in_channels       = config.in_channels,
        hidden_size       = config.hidden_size,
        depth             = config.depth,
        num_heads         = config.num_heads,
        mlp_ratio         = config.mlp_ratio,
        class_dropout_prob= config.class_dropout_prob,
        num_classes       = config.num_classes,
        learn_sigma       = config.learn_sigma,
        # New architecture params — must match training config
        bottleneck_dim    = getattr(config, 'bottleneck_dim',   128),
        aux_depth         = getattr(config, 'aux_depth',          8),
        aux_mid_channels  = getattr(config, 'aux_mid_channels', 128),
    )

    # ------------------------------------------------------------------
    # Load checkpoint
    # Checkpoints saved by CheckpointManager use unwrap_model(), so keys
    # are plain DiT keys (no "module." prefix).
    # But if someone saved the full PixelMeanFlow state_dict, keys start
    # with "model." — handle both cases.
    # ------------------------------------------------------------------
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location='cpu')

    # Strip "model." prefix if checkpoint was saved from PixelMeanFlow wrapper
    if all(k.startswith("model.") for k in list(ckpt.keys())[:5]):
        ckpt = {k[len("model."):]: v for k, v in ckpt.items()
                if k.startswith("model.")}
        print("Detected PixelMeanFlow-wrapped checkpoint — stripped 'model.' prefix.")

    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    if missing:
        print(f"WARNING: {len(missing)} missing keys: {missing[:3]}{'...' if len(missing) > 3 else ''}")
    if unexpected:
        print(f"WARNING: {len(unexpected)} unexpected keys: {unexpected[:3]}{'...' if len(unexpected) > 3 else ''}")
    if not missing and not unexpected:
        print("All keys matched.")

    model.to(device)
    model.eval()

    pmf_model = PixelMeanFlow(model, config)
    pmf_model.to(device)
    pmf_model.eval()

    # ------------------------------------------------------------------
    # Generation — pMF is ONE-STEP (1-NFE)
    #
    # sample() does:  z ~ N(0,I)  →  x_pred  in a single forward pass
    #
    # Internally: model.forward_with_aux(z, t=1, r=0, y)
    #   = Transformer → unpatchify → AuxHead → x_pred
    #
    # No ODE solver. No multi-step iteration. This is the core property
    # of MeanFlow-based models.
    # ------------------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)

    cfg_interval = None
    if args.cfg_interval is not None:
        a, b = args.cfg_interval
        cfg_interval = torch.tensor([[float(a), float(b)]], device=device)

    mode_text = "1-step" if num_steps == 1 else f"{num_steps}-step ({args.schedule})"
    print(
        f"Generating {args.num_samples} samples "
        f"({mode_text}, cfg_scale={args.cfg_scale})..."
    )

    generated = 0
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
        for _ in tqdm(range(0, args.num_samples, args.batch_size)):
            curr_batch = min(args.batch_size, args.num_samples - generated)
            if curr_batch <= 0:
                break

            z = torch.randn(
                curr_batch, config.in_channels,
                config.image_size, config.image_size,
                device=device,
            )

            if args.class_idx is not None:
                y = torch.full((curr_batch,), args.class_idx,
                               device=device, dtype=torch.long)
            else:
                # Random class label, excluding the null/dropout token
                y = torch.randint(0, config.num_classes - 1,
                                  (curr_batch,), device=device)

            interval_in = cfg_interval.repeat(curr_batch, 1) \
                          if cfg_interval is not None else None

            if num_steps == 1:
                # ONE-STEP generation (original behavior)
                samples = pmf_model.sample(
                    z, y,
                    cfg_scale=args.cfg_scale,
                    cfg_interval=interval_in,
                )
            else:
                # MULTI-STEP generation (MeanFlow integration)
                samples = pmf_model.sample_multistep(
                    z, y,
                    num_steps=num_steps,
                    schedule=args.schedule,
                    cfg_scale=args.cfg_scale,
                    cfg_interval=interval_in,
                    final_aux_refine=args.final_aux_refine,
                )

            # [-1, 1] → [0, 1]
            samples = ((samples + 1) / 2).float().clamp(0, 1)

            for j in range(curr_batch):
                save_image(
                    samples[j],
                    os.path.join(output_dir, f"sample_{generated+j:06d}.png"),
                )
            generated += curr_batch

    print(f"\nDone. {generated} samples saved to: {output_dir}")

    return output_dir


def evaluate(args):
    config = get_config(args.config)
    checkpoint_paths = _normalize_checkpoint_paths(args)

    if args.steps:
        steps = args.steps
    else:
        steps = [args.num_steps]

    if any(s < 1 for s in steps):
        raise ValueError("All values in --steps must be >= 1.")

    if args.compute_fid and not args.real_images:
        raise ValueError("--compute_fid requires --real_images.")

    effective_fid_find_deep = args.fid_find_deep
    if args.compute_fid and args.real_images and os.path.isdir(args.real_images):
        root_has_images = _dir_has_images(args.real_images, recursive=False)
        deep_has_images = _dir_has_images(args.real_images, recursive=True)
        if (not root_has_images) and deep_has_images:
            effective_fid_find_deep = True
            print(
                "Detected images in subfolders under real_images while root has none; "
                "forcing recursive search for FID (samples_find_deep=True)."
            )
        elif not deep_has_images:
            print(
                "WARNING: no image files found under real_images (recursive check). "
                "FID will likely fail."
            )

    base_out = os.path.abspath(args.output_dir)
    os.makedirs(base_out, exist_ok=True)

    print(f"Total checkpoints: {len(checkpoint_paths)}")
    print(f"Sampling steps: {steps}")
    print(f"Samples per setting: {args.num_samples}")

    results = []
    total_jobs = len(checkpoint_paths) * len(steps)
    job_idx = 0

    for ckpt_path in checkpoint_paths:
        ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
        for s in steps:
            job_idx += 1
            run_out = os.path.join(base_out, f"{ckpt_name}_step{s}")
            print("\n" + "=" * 80)
            print(f"[{job_idx}/{total_jobs}] checkpoint={ckpt_name}, sample_step={s}")
            print("=" * 80)

            sample_dir = evaluate_single(
                config=config,
                args=args,
                checkpoint_path=ckpt_path,
                output_dir=run_out,
                num_steps=s,
            )

            fid_info = None
            if args.compute_fid:
                print(f"Running FID against real images: {args.real_images}")
                fid_info = _run_fid(
                    sample_dir,
                    args.real_images,
                    args.fid_gpu,
                    find_deep=effective_fid_find_deep,
                    num_workers=args.fid_num_workers,
                )
                print(f"FID command: {fid_info['command']}")
                if fid_info["exit_code"] != 0:
                    print("FID command failed:")
                    print(fid_info["raw_output"])
                elif fid_info["fid"] is None:
                    print("Could not parse FID from fidelity output:")
                    print(fid_info["raw_output"])
                else:
                    print(f"Parsed FID = {fid_info['fid']:.6f}")

            results.append({
                "checkpoint": ckpt_path,
                "checkpoint_name": ckpt_name,
                "sample_step": s,
                "sample_dir": sample_dir,
                "fid_info": fid_info,
            })

    print("\n" + "#" * 80)
    print("Evaluation summary")
    print("#" * 80)

    if args.compute_fid:
        parsed = [
            r for r in results
            if r["fid_info"] is not None and r["fid_info"]["fid"] is not None
        ]
        failed = [
            r for r in results
            if r["fid_info"] is None or r["fid_info"]["fid"] is None
        ]

        if parsed:
            parsed = sorted(parsed, key=lambda x: x["fid_info"]["fid"])
            print("FID ranking (lower is better):")
            for i, r in enumerate(parsed, start=1):
                print(
                    f"{i:02d}. FID={r['fid_info']['fid']:.6f} | "
                    f"{r['checkpoint_name']} | step={r['sample_step']} | dir={r['sample_dir']}"
                )
            best = parsed[0]
            print("\nBest result:")
            print(
                f"FID={best['fid_info']['fid']:.6f} | "
                f"{best['checkpoint_name']} | step={best['sample_step']}"
            )
        else:
            print("No valid FID parsed from outputs.")

        if failed:
            print(f"\nRuns without valid FID: {len(failed)}")
            for r in failed:
                print(f"- {r['checkpoint_name']} | step={r['sample_step']}")
    else:
        print("FID not computed. To enable: --compute_fid --real_images <path>")

    print(f"\nFID evaluation command:")
    print(f"  fidelity --gpu {args.fid_gpu} --fid "
          f"--input1 <generated_dir> "
          f"--input2 {args.real_images if args.real_images else '/path/to/real/images'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="pMF image generation (one-step or multi-step)")

    parser.add_argument("--config",       type=str,   required=True,
                        help="Path to YAML config (same file used for training)")
    parser.add_argument("--checkpoint",   type=str,   default=None,
                        help="Path to one .pt checkpoint")
    parser.add_argument("--checkpoints",  type=str,   nargs="*", default=None,
                        help="Multiple checkpoint paths")
    parser.add_argument("--checkpoint_glob", type=str, default=None,
                        help="Glob pattern for checkpoints, e.g. "
                             "'.../checkpoints/ema_0.9999_step_*.pt'")
    parser.add_argument("--output_dir",   type=str,   default="eval_samples")
    parser.add_argument("--num_samples",  type=int,   default=100,
                        help="How many images to generate "
                             "(default=100 for fast multi-ckpt FID scan)")
    parser.add_argument("--batch_size",   type=int,   default=32)
    parser.add_argument("--num_steps",    type=int,   default=1,
                        help="Number of sampling steps. 1 keeps original one-step behavior.")
    parser.add_argument("--steps",        type=int,   nargs="*", default=None,
                        help="Evaluate multiple sampling steps, e.g. --steps 1 3 5. "
                             "If provided, overrides --num_steps.")
    parser.add_argument("--schedule",     type=str,   default="linear",
                        choices=["linear", "cosine"],
                        help="Time schedule used when num_steps > 1.")
    parser.add_argument("--final_aux_refine", action="store_true",
                        help="Apply AuxHead once after multi-step integration.")
    parser.add_argument("--cfg_scale",    type=float, default=1.0,
                        help="CFG guidance scale. "
                             "1.0 = no CFG (use when cfg_training=False). "
                             "Try 2.0~4.0 if cfg_training=True.")
    parser.add_argument("--cfg_interval", type=float, nargs=2, default=None,
                        metavar=("A", "B"),
                        help="CFG interval, e.g. --cfg_interval 0.1 0.7")
    parser.add_argument("--class_idx",    type=int,   default=None,
                        help="Fix class label: 0=MEL, 1=NV. "
                             "None = random mix (default)")
    parser.add_argument("--compute_fid",  action="store_true",
                        help="Run fidelity --fid after each generation job.")
    parser.add_argument("--real_images",  type=str,   default=None,
                        help="Path to real image directory for FID.")
    parser.add_argument("--fid_gpu",      type=int,   default=0,
                        help="GPU index passed to fidelity.")
    parser.add_argument("--fid_find_deep", action="store_true", default=True,
                        help="Search images recursively for FID inputs "
                             "(recommended for class-subfolder datasets).")
    parser.add_argument("--no_fid_find_deep", action="store_false", dest="fid_find_deep",
                        help="Disable recursive image search for FID inputs.")
    parser.add_argument("--fid_num_workers", type=int, default=1,
                        help="Number of DataLoader workers used by fidelity "
                             "(default=1 for cluster stability).")
    args = parser.parse_args()
    if args.num_steps < 1:
        raise ValueError("--num_steps must be >= 1.")
    evaluate(args)