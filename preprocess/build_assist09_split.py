"""Build unified ASSIST09 train/test split for all LPR baselines."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = REPO_ROOT / "raw_data" / "assist09" / "skill_builder_data.csv"
DEFAULT_OUT = REPO_ROOT / "data_splits" / "assist09"

TRAIN_FRAC = 0.8
MIN_INTERACTIONS = 5


def load_assist09(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        encoding="latin-1",
        low_memory=False,
        usecols=["order_id", "user_id", "skill_id", "correct", "assistment_id"],
    )
    df = df.dropna(subset=["skill_id", "user_id", "order_id", "correct", "assistment_id"])
    df["skill_id"] = df["skill_id"].astype(int)
    df["user_id"] = df["user_id"].astype(int)
    df["order_id"] = df["order_id"].astype(int)
    df["assistment_id"] = df["assistment_id"].astype(int)
    df["correct"] = (pd.to_numeric(df["correct"], errors="coerce").fillna(0).astype(int) > 0).astype(
        np.int8
    )
    return df.sort_values(["user_id", "order_id"]).reset_index(drop=True)


def filter_students(df: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
    counts = df.groupby("user_id").size()
    keep = counts[counts >= min_interactions].index
    return df[df["user_id"].isin(keep)].copy()


def split_train_test(user_ids: np.ndarray, seed: int, train_frac: float) -> tuple[set[int], set[int]]:
    rng = np.random.RandomState(seed)
    uniq = np.unique(user_ids)
    rng.shuffle(uniq)
    n_tr = int(len(uniq) * train_frac)
    train_u = set(int(u) for u in uniq[:n_tr])
    test_u = set(int(u) for u in uniq[n_tr:])
    return train_u, test_u


def build_kc2idx(df: pd.DataFrame) -> dict[str, int]:
    uniq = sorted(df["skill_id"].unique().tolist())
    return {str(k): i for i, k in enumerate(uniq)}


def write_gehrl_sessions(
    frame: pd.DataFrame,
    out_dir: Path,
    user_ids: set[int],
    rel_prefix: str,
    old_to_new: dict[int, int],
    manifest: dict[str, int],
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = 0
    for uid in sorted(user_ids):
        g = frame[frame["user_id"] == uid].sort_values("order_id")
        pairs = [(old_to_new[int(s)], int(c)) for s, c in zip(g["skill_id"], g["correct"])]
        if len(pairs) < 2:
            continue
        rel = f"{rel_prefix}/{idx}.csv"
        path = out_dir / f"{idx}.csv"
        with open(path, "w", encoding="utf-8") as w:
            w.write("skill_id,correct\n")
            for sid, c in pairs:
                w.write(f"{sid},{c}\n")
        manifest[rel] = int(uid)
        idx += 1
    return idx


def export_uno(frame: pd.DataFrame, out_path: Path, item_map: dict[int, int]) -> None:
    data = frame.copy()
    data["session_id"] = data["assistment_id"]
    data["timestamp"] = data["order_id"]
    data["item_id"] = data["skill_id"].map(item_map).astype(int)
    data["action"] = data["correct"].astype(int)
    user_map = {u: i + 1 for i, u in enumerate(sorted(data["user_id"].unique()))}
    data["user_id"] = data["user_id"].map(user_map).astype(int)
    cols = ["user_id", "session_id", "item_id", "timestamp", "action"]
    data[cols].to_csv(out_path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="ASSIST09 → unified 80/20 student split")
    ap.add_argument("--csv", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT, help="Parent dir; writes seed{seed}/")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    ap.add_argument("--min-interactions", type=int, default=MIN_INTERACTIONS)
    ap.add_argument("--force", action="store_true", help="Remove existing output directory")
    args = ap.parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(f"Missing raw CSV: {args.csv}")

    out_dir = args.out_root / f"seed{args.seed}"
    if out_dir.exists():
        if not args.force:
            raise FileExistsError(f"{out_dir} exists; pass --force to rebuild")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    df_raw = load_assist09(args.csv)
    n_users_raw = int(df_raw["user_id"].nunique())
    df = filter_students(df_raw, args.min_interactions)
    n_users_filtered = int(df["user_id"].nunique())

    train_users, test_users = split_train_test(df["user_id"].to_numpy(), args.seed, args.train_frac)
    kc2idx = build_kc2idx(df)
    old_to_new = {int(k): i + 1 for i, k in enumerate(sorted(df["skill_id"].unique()))}

    df = df.copy()
    df["split"] = np.where(df["user_id"].isin(train_users), "train", "test")
    df[["user_id", "order_id", "skill_id", "correct", "assistment_id", "split"]].to_csv(
        out_dir / "interactions.csv", index=False
    )

    with open(out_dir / "train_user_ids.json", "w") as f:
        json.dump(sorted(train_users), f)
    with open(out_dir / "test_user_ids.json", "w") as f:
        json.dump(sorted(test_users), f)

    split_meta = {
        "dataset": "assist09",
        "source_csv": str(args.csv.resolve()),
        "seed": args.seed,
        "train_frac": args.train_frac,
        "test_frac": 1.0 - args.train_frac,
        "min_interactions": args.min_interactions,
        "split_type": "student_level",
        "num_users_raw": n_users_raw,
        "num_users_filtered": n_users_filtered,
        "num_train_users": len(train_users),
        "num_test_users": len(test_users),
        "num_interactions": int(len(df)),
        "num_skills": len(kc2idx),
        "kc2idx": kc2idx,
        "gehrl_skill_id_remap": {str(a): b for a, b in old_to_new.items()},
        "note": "user_id in manifest is raw CSV id; UNO exports factorize within each split file.",
    }
    with open(out_dir / "split_meta.json", "w") as f:
        json.dump(split_meta, f, indent=2)

    fmt = out_dir / "formats"
    uno_dir = fmt / "uno"
    uno_dir.mkdir(parents=True)
    export_uno(df[df["split"] == "train"], uno_dir / "train.csv", old_to_new)
    export_uno(df[df["split"] == "test"], uno_dir / "test.csv", old_to_new)
    with open(uno_dir / "item_id_mapping.json", "w") as f:
        json.dump({str(k): v for k, v in old_to_new.items()}, f, indent=2)

    gehrl_dir = fmt / "gehrl"
    manifest: dict[str, int] = {}
    n_tr = write_gehrl_sessions(df, gehrl_dir / "train", train_users, "train", old_to_new, manifest)
    n_te = write_gehrl_sessions(df, gehrl_dir / "test", test_users, "test", old_to_new, manifest)
    gehrl_meta = {
        "num_skills": len(old_to_new),
        "n_folds": 1,
        "source_csv": str(args.csv.resolve()),
        "unified_split": True,
        "split_root": str(out_dir.resolve()),
        "skill_id_remap": {str(a): b for a, b in old_to_new.items()},
        "note": "train/ and test/ only; no val fold. skill_id column is 1-based contiguous (GEHRL).",
        "session_manifest": manifest,
    }
    with open(gehrl_dir / "meta.json", "w") as f:
        json.dump(gehrl_meta, f, indent=2)
    with open(gehrl_dir / "session_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    split_dir = fmt / "split"
    split_dir.mkdir(parents=True)
    with open(split_dir / "user_split.json", "w") as f:
        json.dump(
            {
                "train_user_ids": sorted(train_users),
                "test_user_ids": sorted(test_users),
                "seed": args.seed,
                "train_frac": args.train_frac,
            },
            f,
            indent=2,
        )

    print(f"Wrote unified split → {out_dir}")
    print(
        f"  users: {n_users_filtered} (filtered from {n_users_raw})  "
        f"train={len(train_users)}  test={len(test_users)}"
    )
    print(f"  interactions={len(df)}  skills={len(kc2idx)}")
    print(f"  gehrl sessions: train={n_tr}  test={n_te}")


if __name__ == "__main__":
    main()
