"""KC-graph token features and prerequisite-ordering metrics.
Graphs live in <processed>/graphs/ (adj_sim.pt, adj_pre.pt), built by preprocessing.
"""
from __future__ import annotations

import os
import torch


@torch.no_grad()
def build_graph_token_features(graphs_dir: str, tok, dim: int = 32) -> torch.Tensor:
    """Per-token graph-structure features [vocab_size, dim]: top-`dim` eigenvectors of
    the symmetric-normalized KC similarity graph (adj_sim.pt), scattered onto every
    token that refers to a concept (LOG/INTER/TGT share the row; specials get zeros)."""
    def _load(name):
        a = torch.load(os.path.join(graphs_dir, name), map_location="cpu")
        return (a.to_dense() if a.is_sparse else a).float()

    K = tok.K
    A = _load("adj_sim.pt")
    A = 0.5 * (A + A.T)
    A.fill_diagonal_(0)
    deg = A.sum(1).clamp(min=1e-6)
    dinv = deg.rsqrt()
    An = dinv[:, None] * A * dinv[None, :]
    dim = min(dim, K)
    _evals, evecs = torch.linalg.eigh(An)
    G = evecs[:, -dim:].contiguous()
    G = G / (G.norm(dim=1, keepdim=True) + 1e-8)

    feat = torch.zeros(tok.vocab_size, dim)
    kc = torch.arange(K)
    if hasattr(tok, "LOG_OFFSET"):
        feat[tok.LOG_OFFSET + 2 * kc] = G
        feat[tok.LOG_OFFSET + 2 * kc + 1] = G
        feat[tok.INTER_OFFSET + kc] = G
        feat[tok.TGT_OFFSET + kc] = G
    else:
        feat[:K] = G
    return feat


@torch.no_grad()
def prereq_violation(gen: torch.Tensor, adj_pre: torch.Tensor,
                     log_kc: torch.Tensor | None, K: int) -> float:
    """Mean number of unmet prerequisites per INTER slot (LOG-aware). A prerequisite
    of the placed concept counts as unmet unless it was in the LOG history (`log_kc`)
    or an earlier slot. adj_pre[a, b] = 1 <=> a is a prerequisite of b."""
    B, L = gen.shape
    dev = gen.device
    adj_pre = adj_pre.to(dev)
    total = 0.0
    for b in range(B):
        avail = torch.zeros(K, device=dev)
        if log_kc is not None:
            lk = log_kc[b]
            avail[lk[lk >= 0]] = 1.0
        for t in range(L):
            c = int(gen[b, t])
            total += float(((adj_pre[:, c] > 0) & (avail < 0.5)).sum())
            avail[c] = 1.0
    return total / (B * L)


def prereq_aware_metric(gen: torch.Tensor, adj_pre: torch.Tensor,
                        log_kc: torch.Tensor | None, K: int) -> float:
    """LOG-aware path-level ORDERING-ONLY correctness (binary per path -> fraction of paths).

    A path scores 1 iff it has NO ordering inversion: for every prerequisite edge a->c where
    the placed concept c has prereq a, if a is ALSO recommended in this path (a is present) it
    must appear BEFORE c -- OR a is already satisfied via the LOG history / an earlier slot.
    Prerequisites that are simply ABSENT from the path (never recommended, not in LOG) are NOT
    penalized (unlike prereq_violation): we only require correct *relative order* of the prereq
    concepts that actually appear. Returns fraction of paths in [0,1] (higher = better ordering)."""
    B, L = gen.shape
    dev = gen.device
    adj_pre = adj_pre.to(dev)
    ok = 0
    for b in range(B):
        p = gen[b]
        in_path = torch.zeros(K, device=dev)
        in_path[p] = 1.0
        avail = torch.zeros(K, device=dev)
        if log_kc is not None:
            lk = log_kc[b]
            avail[lk[lk >= 0]] = 1.0
        good = True
        for t in range(L):
            c = int(p[t])
            if bool(((adj_pre[:, c] > 0) & (in_path > 0.5) & (avail < 0.5)).any()):
                good = False
                break
            avail[c] = 1.0
        ok += int(good)
    return ok / B
