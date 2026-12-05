"""Model-config builder (continuous-conditioning input dim + tunable model size)."""
from omegaconf import OmegaConf


def make_config(
    K: int,
    seq_len: int,
    cond_in_dim: int,
    hidden_size: int = 128,
    cond_dim: int = 64,
    n_blocks: int = 4,
    n_heads: int = 4,
    dropout: float = 0.15,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    num_warmup_steps: int = 500,
    ema: float = 0.9999,
    batch_size: int = 64,
    max_steps: int = 3000,
    diffusion: str = "absorbing_state",
    use_graph_emb: bool = False,
    graph_emb_dim: int = 32,
    scdd_ratio: float = 0.2,
    scdd_gamma: float = 1.0,
    scdd_t_peak: float = 0.5,
    **overrides,
):
    cfg = OmegaConf.create({
        "diffusion": diffusion,
        "parameterization": "subs",
        "T": 0,
        "time_conditioning": False,
        "backbone": "dit",
        "model": {
            "name": "lpr_small",
            "type": "ddit",
            "hidden_size": hidden_size,
            "cond_dim": cond_dim,
            "cond_in_dim": cond_in_dim,
            "length": seq_len,
            "n_blocks": n_blocks,
            "n_heads": n_heads,
            "scale_by_sigma": True,
            "dropout": dropout,
            "use_graph_emb": use_graph_emb,
            "graph_emb_dim": graph_emb_dim,
        },
        "noise": {"type": "loglinear"},
        "forward": {"ratio": scdd_ratio, "gamma": scdd_gamma, "t_peak": scdd_t_peak},
        "training": {
            "ema": ema,
            "antithetic_sampling": True,
            "importance_sampling": False,
            "change_of_variables": False,
            "sampling_eps": 1e-3,
            "compute_loss_on_pad_tokens": False,
            "guidance": None,
        },
        "optim": {"lr": lr, "weight_decay": weight_decay},
        "lr_scheduler": {"num_warmup_steps": num_warmup_steps},
        "loader": {"batch_size": batch_size, "num_workers": 0},
        "trainer": {"max_steps": max_steps, "precision": "bf16-mixed"},
    })
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    return cfg
