"""Build unified Junyi train/test split for all LPR baselines (chunked)."""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TSV = REPO_ROOT / "raw_data" / "junyi" / "junyi_ProblemLog_for_PSLC.txt"
DEFAULT_OUT = REPO_ROOT / "data_splits" / "junyi"

TRAIN_FRAC = 0.8
MIN_INTERACTIONS = 5
MIN_ITEM_INTERACTIONS = 5
CHUNK_SIZE = 1_000_000

USECOLS = ["Anon Student Id", "Session Id", "Problem Start Time", "Outcome", "KC (Exercise)"]
RENAME = {
    "Anon Student Id": "user_id",
    "Session Id": "session_id",
    "Problem Start Time": "order_id",
    "Outcome": "outcome",
    "KC (Exercise)": "skill_id",
}
VALID_OUTCOMES = {"CORRECT", "INCORRECT", "HINT"}


def _clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.rename(columns=RENAME)
    chunk = chunk.dropna(subset=["user_id", "session_id", "order_id", "outcome", "skill_id"])
    chunk = chunk[chunk["outcome"].isin(VALID_OUTCOMES)].copy()
    chunk["user_id"] = chunk["user_id"].astype(str)
    chunk["session_id"] = chunk["session_id"].astype(str)
    chunk["skill_id"] = chunk["skill_id"].astype(str)
    chunk["order_id"] = pd.to_numeric(chunk["order_id"], errors="coerce")
    chunk = chunk.dropna(subset=["order_id"])
    chunk["order_id"] = chunk["order_id"].astype(np.int64)
    chunk["correct"] = chunk["outcome"].map({"CORRECT": 1, "INCORRECT": 0, "HINT": 0}).astype(np.int8)
    return chunk[["user_id", "session_id", "order_id", "skill_id", "correct"]]


def scan_counts(tsv_path: Path) -> tuple[Counter, Counter, int]:
    user_c: Counter = Counter()
    item_c: Counter = Counter()
    n_rows = 0
    for chunk in pd.read_csv(
        tsv_path, sep="\t", usecols=USECOLS, chunksize=CHUNK_SIZE, low_memory=False
    ):
        clean = _clean_chunk(chunk)
        n_rows += len(clean)
        user_c.update(clean["user_id"].tolist())
        item_c.update(clean["skill_id"].tolist())
    return user_c, item_c, n_rows


def split_train_test(user_ids: list[str], seed: int, train_frac: float) -> tuple[set[str], set[str]]:
    rng = np.random.RandomState(seed)
    uniq = np.array(sorted(set(user_ids)))
    rng.shuffle(uniq)
    n_tr = int(len(uniq) * train_frac)
    train_u = set(uniq[:n_tr].tolist())
    test_u = set(uniq[n_tr:].tolist())
    return train_u, test_u


def load_filtered(tsv_path: Path, valid_users: set[str], valid_items: set[str]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        tsv_path, sep="\t", usecols=USECOLS, chunksize=CHUNK_SIZE, low_memory=False
    ):
        clean = _clean_chunk(chunk)
        mask = clean["user_id"].isin(valid_users) & clean["skill_id"].isin(valid_items)
        sub = clean.loc[mask]
        if len(sub):
            parts.append(sub)
    if not parts:
        raise ValueError("No rows after filter")
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values(["user_id", "order_id"]).reset_index(drop=True)


def write_gehrl_split(
    frame: pd.DataFrame,
    train_users: set[str],
    test_users: set[str],
    gehrl_dir: Path,
) -> tuple[int, int, dict[str, str]]:
    """One groupby pass over *frame* (must be sorted by user_id)."""
    gehrl_dir.mkdir(parents=True, exist_ok=True)
    train_dir = gehrl_dir / "train"
    test_dir = gehrl_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    skills = sorted(frame["skill_id"].unique())
    skill_to_id = {k: i + 1 for i, k in enumerate(skills)}
    manifest: dict[str, str] = {}
    n_tr = n_te = 0

    for uid, g in frame.groupby("user_id", sort=True):
        if uid in train_users:
            split, idx, rel_prefix = "train", n_tr, "train"
            out_dir = train_dir
            n_tr += 1
        elif uid in test_users:
            split, idx, rel_prefix = "test", n_te, "test"
            out_dir = test_dir
            n_te += 1
        else:
            continue
        g = g.sort_values("order_id")
        pairs = [(skill_to_id[s], int(c)) for s, c in zip(g["skill_id"], g["correct"])]
        if len(pairs) < 2:
            if split == "train":
                n_tr -= 1
            else:
                n_te -= 1
            continue
        rel = f"{rel_prefix}/{idx}.csv"
        path = out_dir / f"{idx}.csv"
        with open(path, "w", encoding="utf-8") as w:
            w.write("skill_id,correct\n")
            for sid, c in pairs:
                w.write(f"{sid},{c}\n")
        manifest[rel] = uid

    return n_tr, n_te, manifest, skill_to_id


def export_uno(frame: pd.DataFrame, out_path: Path, skill_to_id: dict[str, int]) -> None:
    data = frame.copy()
    data["timestamp"] = data["order_id"]
    data["item_id"] = data["skill_id"].map(skill_to_id).astype(int)
    data["action"] = data["correct"].astype(int)
    user_map = {u: i + 1 for i, u in enumerate(sorted(data["user_id"].unique()))}
    data["user_id"] = data["user_id"].map(user_map).astype(int)
    data["session_id"] = data.groupby("user_id")["session_id"].transform(
        lambda s: pd.factorize(s)[0]
    )
    data[["user_id", "session_id", "item_id", "timestamp", "action"]].to_csv(out_path, index=False)


def _write_exports(
    df: pd.DataFrame,
    out_dir: Path,
    train_users: set[str],
    test_users: set[str],
    skill_to_id: dict,
    kc2idx: dict,
    n_users_raw: int,
    n_users_filtered: int,
    seed: int,
    train_frac: float,
    source_tsv: str | None = None,
) -> None:
    print("[exports] writing format exports …", flush=True)
    fmt = out_dir / "formats"
    uno_dir = fmt / "uno"
    uno_dir.mkdir(parents=True, exist_ok=True)
    train_df = df[df["user_id"].isin(train_users)]
    test_df = df[df["user_id"].isin(test_users)]
    export_uno(train_df, uno_dir / "train.csv", skill_to_id)
    export_uno(test_df, uno_dir / "test.csv", skill_to_id)
    with open(uno_dir / "item_id_mapping.json", "w") as f:
        json.dump(skill_to_id, f, indent=2)

    gehrl_dir = fmt / "gehrl"
    if gehrl_dir.exists():
        shutil.rmtree(gehrl_dir)
    n_tr, n_te, manifest, _ = write_gehrl_split(df, train_users, test_users, gehrl_dir)
    gehrl_meta = {
        "num_skills": len(skill_to_id),
        "n_folds": 1,
        "source_tsv": source_tsv or "",
        "unified_split": True,
        "split_root": str(out_dir.resolve()),
        "skill_id_remap": skill_to_id,
        "note": "train/ and test/ only; skill_id is 1-based contiguous (GEHRL). user_id in manifest is raw Anon Student Id.",
        "session_manifest": manifest,
    }
    with open(gehrl_dir / "meta.json", "w") as f:
        json.dump(gehrl_meta, f, indent=2)
    with open(gehrl_dir / "session_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    split_dir = fmt / "split"
    split_dir.mkdir(parents=True, exist_ok=True)
    with open(split_dir / "user_split.json", "w") as f:
        json.dump(
            {
                "train_user_ids": sorted(train_users),
                "test_user_ids": sorted(test_users),
                "seed": seed,
                "train_frac": train_frac,
            },
            f,
            indent=2,
        )

    print(f"Done exports → {out_dir}", flush=True)
    print(
        f"  users: {n_users_filtered} (filtered from {n_users_raw})  "
        f"train={len(train_users)}  test={len(test_users)}",
        flush=True,
    )
    print(f"  interactions={len(df):,}  skills={len(kc2idx)}", flush=True)
    print(f"  gehrl sessions: train={n_tr}  test={n_te}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Junyi → unified 80/20 student split")
    ap.add_argument("--tsv", type=Path, default=DEFAULT_TSV)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    ap.add_argument("--min-interactions", type=int, default=MIN_INTERACTIONS)
    ap.add_argument("--min-item-interactions", type=int, default=MIN_ITEM_INTERACTIONS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--exports-only",
        action="store_true",
        help="Skip raw TSV scan/load; rebuild formats/ from existing interactions.csv + user id lists",
    )
    args = ap.parse_args()

    out_dir = args.out_root / f"seed{args.seed}"

    if args.exports_only:
        if not (out_dir / "interactions.csv").is_file():
            raise FileNotFoundError(f"--exports-only requires {out_dir}/interactions.csv")
        print(f"[exports-only] loading {out_dir / 'interactions.csv'} …")
        df = pd.read_csv(out_dir / "interactions.csv", dtype={"user_id": str, "session_id": str, "skill_id": str})
        with open(out_dir / "train_user_ids.json") as f:
            train_users = set(json.load(f))
        with open(out_dir / "test_user_ids.json") as f:
            test_users = set(json.load(f))
        with open(out_dir / "split_meta.json") as f:
            split_meta = json.load(f)
        skill_sorted = sorted(df["skill_id"].unique())
        kc2idx = {k: i for i, k in enumerate(skill_sorted)}
        skill_to_id = split_meta.get("gehrl_skill_id_remap") or {
            k: i + 1 for i, k in enumerate(skill_sorted)
        }
        n_users_filtered = int(df["user_id"].nunique())
        n_users_raw = split_meta.get("num_users_raw", n_users_filtered)
        _write_exports(
            df,
            out_dir,
            train_users,
            test_users,
            skill_to_id,
            kc2idx,
            n_users_raw,
            n_users_filtered,
            args.seed,
            args.train_frac,
            split_meta.get("source_tsv"),
        )
        return

    if not args.tsv.is_file():
        raise FileNotFoundError(f"Missing raw TSV: {args.tsv}")

    if out_dir.exists():
        if not args.force:
            raise FileExistsError(f"{out_dir} exists; pass --force to rebuild")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    print(f"[1/3] scanning {args.tsv} …")
    user_c, item_c, n_clean = scan_counts(args.tsv)
    valid_users = {u for u, c in user_c.items() if c >= args.min_interactions}
    valid_items = {k for k, c in item_c.items() if c >= args.min_item_interactions}
    n_users_raw = len(user_c)
    print(
        f"  rows(after outcome filter)={n_clean:,}  users={n_users_raw:,}  "
        f"skills={len(item_c):,}  valid_users={len(valid_users):,}  valid_skills={len(valid_items):,}"
    )

    train_users, test_users = split_train_test(sorted(valid_users), args.seed, args.train_frac)

    print("[2/3] loading filtered interactions …")
    df = load_filtered(args.tsv, valid_users, valid_items)
    n_users_filtered = int(df["user_id"].nunique())

    skill_sorted = sorted(df["skill_id"].unique())
    kc2idx = {k: i for i, k in enumerate(skill_sorted)}
    skill_to_id = {k: i + 1 for i, k in enumerate(skill_sorted)}

    df = df.copy()
    df["split"] = np.where(df["user_id"].isin(train_users), "train", "test")
    df[["user_id", "session_id", "order_id", "skill_id", "correct", "split"]].to_csv(
        out_dir / "interactions.csv", index=False
    )

    with open(out_dir / "train_user_ids.json", "w") as f:
        json.dump(sorted(train_users), f)
    with open(out_dir / "test_user_ids.json", "w") as f:
        json.dump(sorted(test_users), f)

    split_meta = {
        "dataset": "junyi",
        "source_tsv": str(args.tsv.resolve()),
        "seed": args.seed,
        "train_frac": args.train_frac,
        "test_frac": 1.0 - args.train_frac,
        "min_interactions": args.min_interactions,
        "min_item_interactions": args.min_item_interactions,
        "filter_note": "Matches UNO-LPR preprocess_junyi: user>=5, KC(Exercise)>=5, CORRECT/INCORRECT/HINT.",
        "split_type": "student_level",
        "num_users_raw": n_users_raw,
        "num_users_filtered": n_users_filtered,
        "num_train_users": len(train_users),
        "num_test_users": len(test_users),
        "num_interactions": int(len(df)),
        "num_skills": len(kc2idx),
        "kc2idx": kc2idx,
        "gehrl_skill_id_remap": skill_to_id,
        "timestamp_column": "Problem Start Time",
    }
    with open(out_dir / "split_meta.json", "w") as f:
        json.dump(split_meta, f, indent=2)

    _write_exports(
        df,
        out_dir,
        train_users,
        test_users,
        skill_to_id,
        kc2idx,
        n_users_raw,
        n_users_filtered,
        args.seed,
        args.train_frac,
        str(args.tsv.resolve()),
    )


if __name__ == "__main__":
    main()
