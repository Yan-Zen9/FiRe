# Configuration for Pixel MeanFlow (pMF)
import os
import yaml


class Config:
    def __init__(self, config_dict=None):
        if config_dict:
            self.update_from_dict(config_dict)
        else:
            # --- Model ---
            self.image_size          = 256
            self.patch_size          = 16
            self.in_channels         = 3
            self.hidden_size         = 1152
            self.depth               = 28
            self.num_heads           = 16
            self.mlp_ratio           = 4.0
            self.class_dropout_prob  = 0.1
            self.num_classes         = 1001
            self.learn_sigma         = False

            # Bottleneck dim for BottleneckPatchEmbed (from JiT paper Fig 4)
            # pMF Table 8: 128 for B/L models, 256 for H model
            self.bottleneck_dim      = 128

            # AuxHead config (pMF Table 8: depth=8, rest is our design)
            self.aux_depth           = 8
            self.aux_mid_channels    = 128

            # --- Training ---
            self.global_batch_size            = 1024
            self.micro_batch_size             = 32
            self.learning_rate                = 1e-4
            self.weight_decay                 = 0.01
            self.num_epochs                   = 160
            self.mixed_precision              = "bf16"
            self.gradient_accumulation_steps  = 1
            self.grad_clip                    = 1.0

            # --- pMF sampling ---
            self.t_min = 1e-4
            self.t_max = 1.0

            # --- Sampling distribution ---
            # TWO training regimes (pMF Appendix A):
            #
            #   Short run (< 320 epochs):
            #     logit_normal_loc = 0.8   ← concentrates samples at mid-noise
            #     perc_threshold   = 0.8   ← perceptual loss covers most samples
            #
            #   Long run (>= 320 epochs):
            #     logit_normal_loc = 0.0   ← symmetric coverage of full [0,1]
            #     perc_threshold   = 0.6   ← tighter threshold for long run
            #
            # When switching to long run, change BOTH values together.
            self.sampling_dist      = "logit_normal"
            self.logit_normal_loc   = 0.8   # SHORT-RUN default
            self.logit_normal_scale = 0.8
            self.uniform_prob       = 0.1

            # --- CFG ---
            self.cfg_training  = False
            self.cfg_scale_min = 1.0
            self.cfg_scale_max = 7.0

            # --- Optimizer ---
            self.use_muon        = True
            self.muon_lr         = 0.0005
            self.muon_momentum   = 0.95
            self.adam_lr         = 1.0e-5
            self.adam_beta1      = 0.9
            self.adam_beta2      = 0.999

            # --- Loss ---
            self.lambda_perc     = 0.4
            self.perc_threshold  = 0.8   # SHORT-RUN default (change to 0.6 at 320ep)
            self.convnext_weight = 0.1
            self.core_perc_weight = 0.0
            self.core_perc_warmup_steps = 5000
            self.pmf_loss_type = "mse"
            self.pmf_smooth_l1_beta = 0.5
            self.pmf_charbonnier_eps = 1e-3

            # --- EMA ---
            self.ema_decays = [0.9999]
            self.sample_with_ema = True

            # --- LR schedule ---
            self.warmup_steps = 1000
            self.warmup_ratio = 0.03
            self.checkpoint_cleanup = False
            self.checkpoint_keep_last = 2

            # --- Paths ---
            self.data_path      = os.environ.get(
                "IMAGENET_PATH",
                "data/imagenet"
            )
            self.output_dir     = "results"
            self.checkpoint_dir = "checkpoints"
            self.log_dir        = "logs"
            self.seed           = 42

    def update_from_dict(self, d):
        for k, v in d.items():
            if isinstance(v, dict):
                self.update_from_dict(v)
            else:
                setattr(self, k, v)


def load_config(path=None):
    if path is None:
        path = os.environ.get("PMF_CONFIG")
    if path is None:
        base_dir = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        candidates = [
            os.path.join(base_dir, "configs", "pMF-B-16.yaml"),
            os.path.join(base_dir, "configs", "config.yaml"),
        ]
        path = next((p for p in candidates if os.path.exists(p)), candidates[0])

    if os.path.exists(path):
        with open(path, "r") as f:
            yaml_config = yaml.safe_load(f)
        config = Config()
        config.update_from_dict(yaml_config)
        return config
    else:
        print(f"Warning: {path} not found. Using defaults.")
        return Config()


def get_config(path=None):
    return load_config(path)
