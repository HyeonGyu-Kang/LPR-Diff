"""Train the SCDD learning-path infilling model. Defaults come from --config."""
import argparse
import json
import os
import sys

import lightning as LT
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.lpr_dataset import LPRInfillDataset
from config import make_config
from scdd_infill import SCDDInfill


def build_loaders(processed_dir, dkt_dir, batch_size, num_workers):
    train_ds = LPRInfillDataset(processed_dir, dkt_dir, split="train", device="cpu")
    val_ds = LPRInfillDataset(processed_dir, dkt_dir, split="val", device="cpu")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_ds, train_loader, val_loader


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="configs/default.yaml")
    C = OmegaConf.load(pre.parse_known_args()[0].config)
    m, t = C.model, C.train

    p = argparse.ArgumentParser(parents=[pre])
    p.add_argument("--dataset", default="assist09")
    p.add_argument("--L", default="L20")
    p.add_argument("--processed_dir", default=None)
    p.add_argument("--dkt_dir", default=None)
    p.add_argument("--out", default="outputs/")
    p.add_argument("--n_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=t.seed)
    p.add_argument("--max_steps", type=int, default=t.max_steps)
    p.add_argument("--batch_size", type=int, default=t.batch_size)
    p.add_argument("--lr", type=float, default=t.lr)
    p.add_argument("--weight_decay", type=float, default=t.weight_decay)
    p.add_argument("--val_check_interval", type=int, default=t.val_check_interval)
    p.add_argument("--patience", type=int, default=t.patience)
    p.add_argument("--precision", default=t.precision)
    p.add_argument("--prereq_beta", type=float, default=t.prereq_beta)
    p.add_argument("--use_graph_emb", action=argparse.BooleanOptionalAction, default=m.use_graph_emb)
    p.add_argument("--graph_emb_dim", type=int, default=m.graph_emb_dim)
    p.add_argument("--hidden_size", type=int, default=m.hidden_size)
    p.add_argument("--cond_dim", type=int, default=m.cond_dim)
    p.add_argument("--n_blocks", type=int, default=m.n_blocks)
    p.add_argument("--n_heads", type=int, default=m.n_heads)
    p.add_argument("--dropout", type=float, default=m.dropout)
    p.add_argument("--scdd_ratio", type=float, default=m.scdd_ratio)
    p.add_argument("--scdd_gamma", type=float, default=m.scdd_gamma)
    p.add_argument("--scdd_t_peak", type=float, default=m.scdd_t_peak)
    args = p.parse_args()

    processed_dir = args.processed_dir or f"data/processed/{args.dataset}_{args.L}"
    dkt_dir = args.dkt_dir or os.path.join(processed_dir, "dkt")
    LT.seed_everything(args.seed)
    os.makedirs(args.out, exist_ok=True)

    train_ds, train_loader, val_loader = build_loaders(
        processed_dir, dkt_dir, args.batch_size, args.n_workers)
    K, tok = train_ds.K, train_ds.tok
    cond_in_dim = train_ds.cond.shape[1]
    opts = vars(args); opts.pop("config", None)
    cfg = make_config(K=K, seq_len=tok.seq_len, cond_in_dim=cond_in_dim,
                      ema=t.ema, num_warmup_steps=t.num_warmup_steps, **opts)
    inter_lo, inter_hi = tok.INTER_OFFSET, tok.INTER_OFFSET + K

    adj_pre_path = os.path.join(processed_dir, "graphs", "adj_pre.pt")
    if args.prereq_beta > 0 and not os.path.exists(adj_pre_path):
        raise FileNotFoundError(f"--prereq_beta>0 but adj_pre not found at {adj_pre_path}")
    model = SCDDInfill(cfg, vocab_size=tok.vocab_size, mask_index=tok.mask_token_id,
                       inter_start=tok.inter_start, inter_end=tok.inter_end,
                       inter_lo=inter_lo, inter_hi=inter_hi,
                       prereq_beta=args.prereq_beta, adj_pre_path=adj_pre_path)
    if args.use_graph_emb:
        from graph_utils import build_graph_token_features
        feat = build_graph_token_features(os.path.join(processed_dir, "graphs"), tok, args.graph_emb_dim)
        model.backbone.graph_feat.copy_(feat.to(model.backbone.graph_feat.dtype))
    n_params = sum(p.numel() for p in model.backbone.parameters())
    print(f"[train] K={K} seq_len={tok.seq_len} N_train={len(train_ds)} params={n_params/1e6:.2f}M")

    cfg_path = os.path.join(args.out, "model_config.json")
    with open(cfg_path, "w") as f:
        json.dump({"processed_dir": processed_dir, "dkt_dir": dkt_dir, "K": K,
                   "model_type": "scdd",
                   "inter_start": tok.inter_start, "inter_end": tok.inter_end,
                   "inter_lo": inter_lo, "inter_hi": inter_hi,
                   "L_INTER": tok.L_INTER, "seq_len": tok.seq_len,
                   "vocab_size": tok.vocab_size, "cond_in_dim": cond_in_dim,
                   "hidden_size": args.hidden_size, "n_blocks": args.n_blocks,
                   "n_heads": args.n_heads, "cond_dim": args.cond_dim,
                   "prereq_beta": args.prereq_beta, "use_graph_emb": args.use_graph_emb,
                   "graph_emb_dim": args.graph_emb_dim,
                   "scdd_ratio": args.scdd_ratio, "scdd_gamma": args.scdd_gamma,
                   "scdd_t_peak": args.scdd_t_peak}, f, indent=2)

    ckpt = ModelCheckpoint(dirpath=os.path.join(args.out, "ckpt"), monitor="val/loss",
                           mode="min", save_top_k=1, save_last=True, filename="best",
                           auto_insert_metric_name=False)
    trainer = LT.Trainer(
        accelerator="gpu", devices=1, precision=args.precision, max_steps=args.max_steps,
        val_check_interval=args.val_check_interval, check_val_every_n_epoch=None,
        log_every_n_steps=10, gradient_clip_val=1.0,
        callbacks=[ckpt, EarlyStopping(monitor="val/loss", mode="min", patience=args.patience),
                   LearningRateMonitor(logging_interval="step")],
        logger=CSVLogger(args.out, name="logs"), default_root_dir=args.out)
    trainer.fit(model, train_loader, val_loader)

    best_path = ckpt.best_model_path or ckpt.last_model_path
    score = ckpt.best_model_score
    with open(cfg_path) as f:
        mc = json.load(f)
    mc["best_val_loss"] = float(score) if score is not None else float("nan")
    mc["best_ckpt"] = best_path
    with open(cfg_path, "w") as f:
        json.dump(mc, f, indent=2)
    print(f"[train] done. best val/loss={mc['best_val_loss']:.4f} @ {best_path}")


if __name__ == "__main__":
    main()
