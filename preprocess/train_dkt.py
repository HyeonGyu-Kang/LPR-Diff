"""Train DKT on path data (treats each path as a sequence)."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.kt.dkt import DKT


class KTSeqDataset(Dataset):
    """Wraps (kc[N,L], corr[N,L]) for next-step DKT training.
    Input at step t: (kc_t, corr_t); target: corr_{t+1} on kc_{t+1}.
    """

    def __init__(self, kc: torch.Tensor, corr: torch.Tensor, indices: torch.Tensor):
        self.kc = kc
        self.corr = corr
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        return {"kc": self.kc[idx], "corr": self.corr[idx]}


def _epoch(
    model: DKT,
    loader: DataLoader,
    device: torch.device,
    optim: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    """One pass; returns (loss, AUC).  optim=None → eval mode."""
    train = optim is not None
    model.train(train)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    total_loss = 0.0
    total_n = 0
    all_pred: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    grad_ctx = torch.enable_grad() if train else torch.no_grad()
    with grad_ctx:
        for batch in loader:
            kc = batch["kc"].to(device)
            corr = batch["corr"].to(device)
            inp_kc, inp_c = kc[:, :-1], corr[:, :-1]
            tgt_kc, tgt_c = kc[:, 1:], corr[:, 1:].float()
            logits = model(inp_kc, inp_c)
            tgt_logits = logits.gather(-1, tgt_kc.unsqueeze(-1)).squeeze(-1)
            loss = bce(tgt_logits, tgt_c).mean()
            if train:
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optim.step()
            total_loss += float(loss.item()) * tgt_logits.numel()
            total_n += int(tgt_logits.numel())
            all_pred.append(torch.sigmoid(tgt_logits).detach().cpu().reshape(-1).numpy())
            all_y.append(tgt_c.detach().cpu().reshape(-1).numpy())
    y = np.concatenate(all_y)
    p = np.concatenate(all_pred)
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")
    return total_loss / max(total_n, 1), auc


def train_dkt(
    processed_dir: str,
    out_dir: str,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden_dim: int = 128,
    num_layers: int = 2,
    device: str = "cuda",
    seed: int = 0,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)
    with open(os.path.join(processed_dir, "meta.json")) as f:
        meta = json.load(f)
    K = int(meta["K"])
    kc = torch.load(os.path.join(processed_dir, "kc_paths.pt")).long()
    corr = torch.load(os.path.join(processed_dir, "corr_paths.pt")).long()
    train_idx = torch.load(os.path.join(processed_dir, "train_idx.pt"))
    val_idx = torch.load(os.path.join(processed_dir, "val_idx.pt"))
    test_idx = torch.load(os.path.join(processed_dir, "test_idx.pt"))

    train_ds = KTSeqDataset(kc, corr, train_idx)
    val_ds = KTSeqDataset(kc, corr, val_idx)
    test_ds = KTSeqDataset(kc, corr, test_idx)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True, generator=loader_gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = DKT(num_kcs=K, hidden_dim=hidden_dim, num_layers=num_layers).to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val = -1.0
    best_state = None
    history = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_auc = _epoch(model, train_loader, dev, optim)
        va_loss, va_auc = _epoch(model, val_loader, dev, None)
        history.append({"epoch": ep, "train_loss": tr_loss, "train_auc": tr_auc, "val_loss": va_loss, "val_auc": va_auc})
        print(f"[dkt] ep {ep:02d}  train loss={tr_loss:.4f} auc={tr_auc:.4f}  val loss={va_loss:.4f} auc={va_auc:.4f}  ({time.time()-t0:.1f}s)")
        if va_auc > best_val:
            best_val = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    te_loss, te_auc = _epoch(model, test_loader, dev, None)
    print(f"[dkt] TEST  loss={te_loss:.4f}  auc={te_auc:.4f}")

    torch.save(model.state_dict(), os.path.join(out_dir, "dkt.pt"))
    with open(os.path.join(out_dir, "dkt_meta.json"), "w") as f:
        json.dump(
            {"K": K, "hidden_dim": hidden_dim, "num_layers": num_layers, "test_auc": te_auc, "history": history},
            f,
            indent=2,
        )
    return {"test_auc": te_auc, "val_auc": best_val}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for reproducible DKT training (init + shuffle)")
    a = ap.parse_args()
    train_dkt(
        processed_dir=a.processed,
        out_dir=a.out,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        hidden_dim=a.hidden_dim,
        num_layers=a.num_layers,
        device=a.device,
        seed=a.seed,
    )
