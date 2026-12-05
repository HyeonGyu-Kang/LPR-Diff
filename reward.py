"""Reward = DKT goal mastery-gain for a (LOG, path, GOAL) episode.

reward = mean_{kc in GOAL} [ DKT_mastery(LOG + path)[kc] - DKT_mastery(LOG)[kc] ]

Same frozen DKT used for the conditioning embedding (circularity noted in report).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def cal_gain(prefix_enc: torch.Tensor, merge_enc: torch.Tensor, goal_kcs: torch.Tensor):
    """before/after [B,K]; goal_kcs [B,G] (-1 pad) -> [B] mean gain over goal KCs."""
    gain = merge_enc - prefix_enc
    mask = (goal_kcs >= 0).float()
    idx = goal_kcs.clamp(min=0)
    g = torch.gather(gain, 1, idx)
    return (g * mask).sum(1) / mask.sum(1).clamp(min=1)


@torch.no_grad()
def gain_reward(dkt, prefix_hist: torch.Tensor, paths: torch.Tensor,
                goal_kcs: torch.Tensor, batch: int = 2048):
    """[B] reward for each episode. Tensors on the DKT's device."""
    outs = []
    total_batch = prefix_hist.shape[0]
    for i in range(0, total_batch, batch):
        idx = slice(i, min(i + batch, prefix_hist.shape[0]))
        prefix_enc = dkt.encode_state(prefix_hist[idx])
        merge_enc = dkt.simulate_path(prefix_hist[idx], paths[idx])
        outs.append(cal_gain(prefix_enc, merge_enc, goal_kcs[idx]))
    return torch.cat(outs)
