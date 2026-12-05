"""LPR learning-path infilling dataset (hybrid: discrete tokens + KT embedding cond).

Consumes the .pt tensors produced by the preprocessing pipeline:
    kc_paths.pt    [N, L_INTER]      INTER concepts (diffusion target)
    corr_paths.pt  [N, L_INTER]      INTER correctness (dropped from tokens)
    prefix_hist.pt [N, L_LOG, 2]     LOG history (kc, correct)
    tail_kcs.pt    [N, L_TGT]        TGT / goal concepts
    {train,val,test}_idx.pt          per-student splits
    meta.json      {K, L, ...}

Produces, per example:
    input_ids      [seq_len]   long   the clean serialized sequence
    attention_mask [seq_len]   long   1 on the INTER infill span, 0 elsewhere
    cond           [2K]        float  [ DKT knowledge_state(LOG) | goal_multihot(TGT) ]

The frozen DKT (pretrained) turns the LOG history into a continuous knowledge-state
vector; the goal is a target multi-hot. Both are precomputed once (DKT is frozen).
"""
from __future__ import annotations

import json
import os
import sys

import torch
from torch.utils.data import Dataset

from .lpr_tokenizer import LPRTokenizer

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from models.kt.dkt import DKT


def _load_meta(processed_dir: str) -> dict:
    with open(os.path.join(processed_dir, "meta.json")) as f:
        return json.load(f)


def load_dkt(dkt_dir: str, device: str = "cpu") -> tuple[DKT, dict]:
    with open(os.path.join(dkt_dir, "dkt_meta.json")) as f:
        dmeta = json.load(f)
    model = DKT(
        num_kcs=int(dmeta["K"]),
        hidden_dim=int(dmeta["hidden_dim"]),
        num_layers=int(dmeta["num_layers"]),
    )
    model.load_state_dict(torch.load(os.path.join(dkt_dir, "dkt.pt"), map_location=device, weights_only=True))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dmeta


@torch.no_grad()
def build_cond(
    dkt: DKT,
    prefix_hist: torch.Tensor,
    tail_kcs: torch.Tensor,
    K: int,
    device: str = "cpu",
    batch: int = 1024,
) -> torch.Tensor:
    """[N, 2K] = [ knowledge_state(LOG) | goal_multihot(TGT) ]."""
    N = prefix_hist.shape[0]
    dev = torch.device(device)
    out = torch.empty(N, 2 * K, dtype=torch.float32, device=dev)
    for s in range(0, N, batch):
        e = min(s + batch, N)
        ph = prefix_hist[s:e].to(dev)
        state = dkt.encode_state(ph).float()
        goal = torch.zeros(e - s, K, device=dev)
        tk = tail_kcs[s:e].to(dev)
        valid = tk >= 0
        rows = torch.arange(e - s, device=dev).unsqueeze(1).expand_as(tk)[valid]
        goal[rows, tk[valid]] = 1.0
        out[s:e] = torch.cat([state, goal], dim=-1)
    return out


def build_sequences(
    tok: LPRTokenizer,
    kc_paths: torch.Tensor,
    prefix_hist: torch.Tensor,
    tail_kcs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized serialization -> (input_ids [N, seq_len], attention_mask [N, seq_len])."""
    N = kc_paths.shape[0]
    ids = torch.full((N, tok.seq_len), tok.PAD, dtype=torch.long)
    attn = torch.zeros((N, tok.seq_len), dtype=torch.long)

    ids[:, tok.bos_pos] = tok.BOS
    ids[:, tok.sep1_pos] = tok.SEP1
    ids[:, tok.sep2_pos] = tok.SEP2
    ids[:, tok.eos_pos] = tok.EOS

    log_kc = prefix_hist[..., 0]
    log_c = prefix_hist[..., 1]
    log_tok = tok.LOG_OFFSET + log_kc.clamp(min=0) * 2 + (log_c > 0).long()
    log_tok = torch.where(log_kc >= 0, log_tok, torch.full_like(log_tok, tok.PAD))
    ids[:, tok.log_start:tok.log_end] = log_tok
    inter_tok = tok.INTER_OFFSET + kc_paths.clamp(min=0)
    inter_tok = torch.where(kc_paths >= 0, inter_tok, torch.full_like(inter_tok, tok.PAD))
    ids[:, tok.inter_start:tok.inter_end] = inter_tok
    attn[:, tok.inter_start:tok.inter_end] = 1

    tgt_tok = tok.TGT_OFFSET + tail_kcs.clamp(min=0)
    tgt_tok = torch.where(tail_kcs >= 0, tgt_tok, torch.full_like(tgt_tok, tok.PAD))
    ids[:, tok.tgt_start:tok.tgt_end] = tgt_tok

    return ids, attn

class LPRInfillDataset(Dataset):
    def __init__(
        self,
        processed_dir: str,
        dkt_dir: str,
        split: str = "train",
        device: str = "cpu",
    ):
        meta = _load_meta(processed_dir)

        L_INTER = int(meta["L"])
        L_LOG = int(meta.get("prefix_block", meta.get("prefix_pad_max")))
        L_TGT = int(meta.get("tail_block", meta.get("goal_seg_pad_max")))

        self.K = int(meta["K"])
        self.tok = LPRTokenizer(K=self.K, L_LOG=L_LOG, L_INTER=L_INTER, L_TGT=L_TGT)

        kc = torch.load(os.path.join(processed_dir, "kc_paths.pt"), weights_only=True).long()
        prefix = torch.load(os.path.join(processed_dir, "prefix_hist.pt"), weights_only=True).long()
        tail = torch.load(os.path.join(processed_dir, "tail_kcs.pt"), weights_only=True).long()

        dkt, dmeta = load_dkt(dkt_dir, device=device)
        assert int(dmeta["K"]) == self.K, (dmeta["K"], self.K)

        self.input_ids, self.attention_mask = build_sequences(self.tok, kc, prefix, tail)
        cond_cache = os.path.join(dkt_dir, f"cond_all_K{self.K}_N{int(prefix.shape[0])}.pt")
        self.cond = None
        if os.path.exists(cond_cache):
            try:
                self.cond = torch.load(cond_cache, weights_only=True).to(device)
            except Exception:
                self.cond = None
        if self.cond is None:
            self.cond = build_cond(dkt, prefix, tail, self.K, device=device)
            try:
                tmp = f"{cond_cache}.tmp.{os.getpid()}"
                torch.save(self.cond.cpu(), tmp)
                os.replace(tmp, cond_cache)
            except Exception:
                pass

        idx = torch.load(os.path.join(processed_dir, f"{split}_idx.pt"), weights_only=True).long()
        self.indices = idx

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        j = int(self.indices[i])
        return {
            "input_ids": self.input_ids[j],
            "attention_mask": self.attention_mask[j],
            "cond": self.cond[j],
        }
