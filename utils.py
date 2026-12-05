"""Model loading (from a saved config + EMA weights) and the E_p metric."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import make_config
from scdd_infill import SCDDInfill


@torch.no_grad()
def ep_metric(dkt, prefix, paths, goal):
    """UNO-style E_p (%) over students with headroom. goal [B,G] (-1 pad)."""
    before = dkt.encode_state(prefix)
    after = dkt.simulate_path(prefix, paths)
    eps = []
    for i in range(prefix.shape[0]):
        g = torch.unique(goal[i][goal[i] >= 0])
        if len(g) == 0:
            continue
        init = (before[i, g] > 0.5).sum().item()
        fin = (after[i, g] > 0.5).sum().item()
        full = len(g)
        if init >= full:
            continue
        eps.append((fin - init) / (full - init) * 100)
    return float(np.mean(eps)), len(eps)


def load_model(run_meta, ckpt_path, dev):
    cfg = make_config(K=run_meta["K"], seq_len=run_meta["seq_len"],
                      cond_in_dim=run_meta["cond_in_dim"],
                      hidden_size=run_meta["hidden_size"], cond_dim=run_meta["cond_dim"],
                      n_blocks=run_meta["n_blocks"], n_heads=run_meta["n_heads"],
                      diffusion=run_meta.get("diffusion", "absorbing_state"),
                      use_graph_emb=run_meta.get("use_graph_emb", False),
                      graph_emb_dim=run_meta.get("graph_emb_dim", 32),
                      scdd_ratio=run_meta.get("scdd_ratio", 0.2),
                      scdd_gamma=run_meta.get("scdd_gamma", 1.0),
                      scdd_t_peak=run_meta.get("scdd_t_peak", 0.5))
    model = SCDDInfill(cfg, vocab_size=run_meta["vocab_size"],
                     mask_index=run_meta["vocab_size"] - 1,
                     inter_start=run_meta.get("inter_start"), inter_end=run_meta.get("inter_end"),
                     inter_lo=run_meta.get("inter_lo"), inter_hi=run_meta.get("inter_hi"))
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"], strict=True)
    ema_state = ckpt.get("ema")
    if ema_state is not None:
        shadow = ema_state["shadow_params"]
        params = [p for p in model.backbone.parameters() if p.requires_grad]
        assert len(shadow) == len(params), (len(shadow), len(params))
        for s, p in zip(shadow, params):
            p.data.copy_(s.data.to(p.device))
    return model.to(dev).eval()
