"""Path extraction from interaction logs (ASSIST09 / Junyi). Attempt-level windows."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset



def load_assist09(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        encoding="latin-1",
        low_memory=False,
        usecols=["order_id", "user_id", "skill_id", "correct"],
    )
    df = df.dropna(subset=["skill_id", "user_id", "order_id", "correct"])
    df["skill_id"] = df["skill_id"].astype(int)
    df["user_id"] = df["user_id"].astype(int)
    df["order_id"] = df["order_id"].astype(int)
    df["correct"] = (df["correct"].astype(int) > 0).astype(np.int8)
    return df.rename(columns={"skill_id": "kc_raw", "order_id": "ts"})


def load_junyi(tsv_path: str) -> pd.DataFrame:
    cols = ["Anon Student Id", "Time", "KC (Exercise)", "Outcome"]
    df = pd.read_csv(tsv_path, sep="\t", usecols=cols, low_memory=False)
    df = df.dropna(subset=cols)
    df = df[df["Outcome"].isin(["CORRECT", "INCORRECT"])].copy()
    df["correct"] = (df["Outcome"] == "CORRECT").astype(np.int8)
    df = df.rename(
        columns={
            "Anon Student Id": "user_id",
            "Time": "ts",
            "KC (Exercise)": "kc_raw",
        }
    )[["user_id", "ts", "kc_raw", "correct"]]
    df["ts"] = df["ts"].astype(np.int64)
    return df


def load_junyi_split(csv_path: str) -> pd.DataFrame:
    """Standardized ``data_splits`` interactions.csv for Junyi (canonical artifact from
    ``build_junyi_split.py``): comma-separated with ``user_id``/``order_id`` int, ``skill_id``
    = KC/exercise-name strings, ``correct`` in {0,1}. This is what the EduDiff pipeline should
    consume (not the raw PSLC TSV that :func:`load_junyi` parses)."""
    df = pd.read_csv(
        csv_path, low_memory=False,
        usecols=["user_id", "order_id", "skill_id", "correct"],
    )
    df = df.dropna(subset=["user_id", "order_id", "skill_id", "correct"])
    df["user_id"] = df["user_id"].astype(np.int64)
    df["order_id"] = df["order_id"].astype(np.int64)
    df["correct"] = (df["correct"].astype(int) > 0).astype(np.int8)
    df["skill_id"] = df["skill_id"].astype(str)
    return df.rename(columns={"skill_id": "kc_raw", "order_id": "ts"})



def build_kc_vocab(df: pd.DataFrame) -> Dict:
    uniq = sorted(df["kc_raw"].unique().tolist())
    kc2idx = {kc: i for i, kc in enumerate(uniq)}
    return kc2idx


def filter_students(df: pd.DataFrame, min_interactions: int = 5) -> pd.DataFrame:
    counts = df.groupby("user_id").size()
    keep = counts[counts >= min_interactions].index
    return df[df["user_id"].isin(keep)].copy()



def extract_paths(
    df: pd.DataFrame,
    kc2idx: Dict,
    length: int = 20,
    stride: int | None = None,
    prefix_max: int = 80,
) -> Dict[str, np.ndarray]:
    """Sliding-window paths per student (``L`` attempts, repetition allowed).

    Also stores **prefix** interactions strictly **before** each window start
    (last ``prefix_max`` attempts, ``-1`` padded) for DKT rollouts.

    Default ``stride`` is ``max(1, length // 2)`` when ``stride is None``.
    """
    if stride is None:
        stride = max(1, length // 2)
    df = df.sort_values(["user_id", "ts"])
    df["kc_idx"] = df["kc_raw"].map(kc2idx).astype(np.int32)
    kc_paths: List[np.ndarray] = []
    corr_paths: List[np.ndarray] = []
    prefix_hist: List[np.ndarray] = []
    user_ids: List[int] = []

    for uid, g in df.groupby("user_id", sort=False):
        kcs = g["kc_idx"].to_numpy()
        cs = g["correct"].to_numpy().astype(np.int8)
        n = len(kcs)
        if n < length:
            continue
        for start in range(0, n - length + 1, stride):
            kc_paths.append(kcs[start : start + length])
            corr_paths.append(cs[start : start + length])
            pk = kcs[:start]
            pc = cs[:start]
            if pk.size > prefix_max:
                pk = pk[-prefix_max:]
                pc = pc[-prefix_max:]
            pref = np.full((prefix_max, 2), -1, dtype=np.int64)
            if pk.size > 0:
                pref[prefix_max - pk.size :, 0] = pk
                pref[prefix_max - pk.size :, 1] = pc
            prefix_hist.append(pref)
            user_ids.append(uid)

    return {
        "kc_paths": np.stack(kc_paths).astype(np.int32),
        "corr_paths": np.stack(corr_paths).astype(np.int8),
        "prefix_hist": np.stack(prefix_hist).astype(np.int64),
        "user_ids": np.asarray(user_ids, dtype=np.int64),
        "tail_kcs": None,
    }


def _segment_lengths_proportional(n: int, pf: float, mf: float, tf: float) -> Tuple[int, int, int]:
    """Split ``n`` into prefix / mid / tail counts (floor + remainder to tail)."""
    if abs(pf + mf + tf - 1.0) > 1e-5:
        raise ValueError(f"prefix_frac+mid_frac+tail_frac must sum to 1, got {pf}+{mf}+{tf}")
    p = int(pf * n)
    m = int(mf * n)
    t = n - p - m
    while m < 1 and t > 1:
        m += 1
        t -= 1
    while p < 1 and m > 1:
        p += 1
        m -= 1
    while p < 1 and t > 1:
        p += 1
        t -= 1
    while m < 1 and p > 1:
        p -= 1
        m += 1
    return p, m, t


def extract_paths_proportional_log(
    df: pd.DataFrame,
    kc2idx: Dict,
    path_len: int,
    prefix_frac: float = 0.6,
    mid_frac: float = 0.2,
    tail_frac: float = 0.2,
) -> Dict[str, np.ndarray]:
    """One sample per student: split **full log length** ``n`` into ``prefix | mid | tail``.

    - ``prefix_hist``: first ``p ≈ prefix_frac * n`` attempts (``-1`` padded to batch max).
    - ``kc_paths`` / ``corr_paths``: first ``path_len`` attempts of the **mid** segment (requires ``mid >= path_len``).
    - ``tail_kcs``: KCs in the **tail** segment (goal multi-hot; ``-1`` padded to batch max).

    Fractions apply to the student's **entire** interaction sequence (by time), not fixed attempt counts.
    """
    df = df.sort_values(["user_id", "ts"]).copy()
    df["kc_idx"] = df["kc_raw"].map(kc2idx).astype(np.int32)

    valid: List[Tuple[int, np.ndarray, np.ndarray, int, int, int]] = []
    for uid, g in df.groupby("user_id", sort=False):
        kcs = g["kc_idx"].to_numpy()
        cs = g["correct"].to_numpy().astype(np.int8)
        n = len(kcs)
        p, m, t = _segment_lengths_proportional(n, prefix_frac, mid_frac, tail_frac)
        if m < path_len or p < 1 or t < 1:
            continue
        valid.append((int(uid), kcs, cs, p, m, t))

    if not valid:
        raise ValueError(
            "no proportional paths: students need longer logs or lower --length "
            "(mid segment length must be >= L for each kept student)"
        )

    p_max = max(v[3] for v in valid)
    t_max = max(v[5] for v in valid)

    pref_out: List[np.ndarray] = []
    kc_paths: List[np.ndarray] = []
    corr_paths: List[np.ndarray] = []
    tail_out: List[np.ndarray] = []
    user_ids: List[int] = []

    for uid, kcs, cs, p, m, t in valid:
        p0, p1 = 0, p
        m0 = p1
        t0, t1 = p1 + m, p1 + m + t
        pref = np.stack([kcs[p0:p1], cs[p0:p1]], axis=-1).astype(np.int64)
        pad_p = np.full((p_max, 2), -1, dtype=np.int64)
        pad_p[p_max - p :, :] = pref
        tail = kcs[t0:t1].astype(np.int64)
        pad_t = np.full((t_max,), -1, dtype=np.int64)
        pad_t[: tail.size] = tail
        pref_out.append(pad_p)
        kc_paths.append(kcs[m0 : m0 + path_len])
        corr_paths.append(cs[m0 : m0 + path_len])
        tail_out.append(pad_t)
        user_ids.append(uid)

    return {
        "kc_paths": np.stack(kc_paths).astype(np.int32),
        "corr_paths": np.stack(corr_paths).astype(np.int8),
        "prefix_hist": np.stack(pref_out).astype(np.int64),
        "tail_kcs": np.stack(tail_out).astype(np.int64),
        "user_ids": np.asarray(user_ids, dtype=np.int64),
        "prefix_pad_max": p_max,
        "goal_seg_pad_max": t_max,
    }


def extract_paths_fixed_blocks(
    df: pd.DataFrame,
    kc2idx: Dict,
    prefix_block: int,
    path_len: int,
    tail_block: int,
) -> Dict[str, np.ndarray]:
    """Legacy: non-overlapping **fixed attempt counts** ``prefix_block | path_len | tail_block``.

    Prefer ``partition=proportional`` (0.6/0.2/0.2 of each student's **full** log length).

    - ``prefix_hist``: exactly ``prefix_block`` attempts ``(kc, corr)`` (no ``-1`` pad).
    - ``kc_paths`` / ``corr_paths``: the middle ``path_len`` attempts (diffusion target).
    - ``tail_kcs``: last ``tail_block`` KCs (goal sampling only; not the diffusion target).
    """
    block = prefix_block + path_len + tail_block
    df = df.sort_values(["user_id", "ts"])
    df["kc_idx"] = df["kc_raw"].map(kc2idx).astype(np.int32)
    kc_paths: List[np.ndarray] = []
    corr_paths: List[np.ndarray] = []
    prefix_hist: List[np.ndarray] = []
    tail_kcs: List[np.ndarray] = []
    user_ids: List[int] = []

    for uid, g in df.groupby("user_id", sort=False):
        kcs = g["kc_idx"].to_numpy()
        cs = g["correct"].to_numpy().astype(np.int8)
        n = len(kcs)
        if n < block:
            continue
        for b in range(0, n - block + 1, block):
            p0, p1 = b, b + prefix_block
            m0, m1 = p1, p1 + path_len
            t0, t1 = m1, m1 + tail_block
            pref = np.stack([kcs[p0:p1], cs[p0:p1]], axis=-1).astype(np.int64)
            kc_paths.append(kcs[m0:m1])
            corr_paths.append(cs[m0:m1])
            prefix_hist.append(pref)
            tail_kcs.append(kcs[t0:t1])
            user_ids.append(uid)

    return {
        "kc_paths": np.stack(kc_paths).astype(np.int32),
        "corr_paths": np.stack(corr_paths).astype(np.int8),
        "prefix_hist": np.stack(prefix_hist).astype(np.int64),
        "tail_kcs": np.stack(tail_kcs).astype(np.int32),
        "user_ids": np.asarray(user_ids, dtype=np.int64),
    }



TRAIN_STUDENT_FRAC = 7 / 10
VAL_STUDENT_FRAC = 1.5 / 10


def split_by_student(
    user_ids: np.ndarray,
    seed: int = 0,
    train_frac: float = TRAIN_STUDENT_FRAC,
    val_frac: float = VAL_STUDENT_FRAC,
) -> Dict[str, np.ndarray]:
    """Split **students** (not path rows): ``train_frac`` / ``val_frac`` / remainder.

    Default matches **7 : 1.5 : 1.5** (i.e. 70% / 15% / 15% of students).
    """
    rng = np.random.RandomState(seed)
    uniq = np.unique(user_ids)
    rng.shuffle(uniq)
    n = len(uniq)
    n_tr = int(n * train_frac)
    n_va = int(n * val_frac)
    train_u = set(uniq[:n_tr].tolist())
    val_u = set(uniq[n_tr : n_tr + n_va].tolist())
    train_idx, val_idx, test_idx = [], [], []
    for i, u in enumerate(user_ids):
        if u in train_u:
            train_idx.append(i)
        elif u in val_u:
            val_idx.append(i)
        else:
            test_idx.append(i)
    return {
        "train_idx": np.asarray(train_idx, dtype=np.int64),
        "val_idx": np.asarray(val_idx, dtype=np.int64),
        "test_idx": np.asarray(test_idx, dtype=np.int64),
    }



@dataclass
class PathTensors:
    kc: torch.Tensor
    corr: torch.Tensor
    prefix_hist: torch.Tensor
    user_ids: torch.Tensor
    K: int
    L: int


def load_path_tensors(processed_dir: str) -> PathTensors:
    kc = torch.load(os.path.join(processed_dir, "kc_paths.pt"))
    corr = torch.load(os.path.join(processed_dir, "corr_paths.pt"))
    user_ids = torch.load(os.path.join(processed_dir, "user_ids.pt"))
    pref_path = os.path.join(processed_dir, "prefix_hist.pt")
    if os.path.isfile(pref_path):
        prefix_hist = torch.load(pref_path)
    else:
        prefix_hist = torch.full((kc.size(0), 1, 2), -1, dtype=torch.long)
    with open(os.path.join(processed_dir, "meta.json")) as f:
        meta = json.load(f)
    return PathTensors(
        kc=kc.long(),
        corr=corr.long(),
        prefix_hist=prefix_hist.long(),
        user_ids=user_ids.long(),
        K=int(meta["K"]),
        L=int(meta["L"]),
    )


class PathDataset(Dataset):
    """Yields (kc_path, corr_path) for DKT training and diffusion training."""

    def __init__(
        self,
        kc: torch.Tensor,
        corr: torch.Tensor,
        indices: torch.Tensor,
        return_levels: torch.Tensor | None = None,
    ):
        self.kc = kc
        self.corr = corr
        self.indices = indices
        self.return_levels = return_levels

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        item = {"kc": self.kc[idx], "corr": self.corr[idx]}
        if self.return_levels is not None:
            item["ret"] = self.return_levels[idx]
        return item



def split_from_user_split(
    user_ids: np.ndarray,
    user_split_path: str,
    seed: int = 0,
    val_frac: float = 10.0 / 80.0,
) -> Dict[str, np.ndarray]:
    """Honor an EXTERNAL canonical student split (data_splits' formats/split/user_split.json,
    shape {"train_user_ids": [...], "test_user_ids": [...]}).

    TEST = canonical test users (kept exactly, i.e. the canonical 20%). VAL is carved from the
    canonical TRAIN users actually present in these paths (``val_frac`` OF THE TRAIN users,
    shuffled by ``seed``); the rest of canonical train = TRAIN. With the canonical 80:20 train:test
    and val_frac=10/80, this yields the requested 70:10:20 (train:val:test) over students.
    Paths whose student is in neither canonical set are dropped from all splits.
    """
    with open(user_split_path) as f:
        js = json.load(f)
    train_users = set(int(u) for u in js["train_user_ids"])
    test_users = set(int(u) for u in js["test_user_ids"])
    present_train = np.array(sorted({int(u) for u in user_ids.tolist() if int(u) in train_users}))
    rng = np.random.RandomState(seed)
    rng.shuffle(present_train)
    n_va = int(len(present_train) * val_frac)
    val_users = set(present_train[:n_va].tolist())
    train_idx, val_idx, test_idx = [], [], []
    for i, u in enumerate(user_ids.tolist()):
        u = int(u)
        if u in test_users:
            test_idx.append(i)
        elif u in val_users:
            val_idx.append(i)
        elif u in train_users:
            train_idx.append(i)
    return {
        "train_idx": np.asarray(train_idx, dtype=np.int64),
        "val_idx": np.asarray(val_idx, dtype=np.int64),
        "test_idx": np.asarray(test_idx, dtype=np.int64),
    }


def preprocess(
    raw_path: str,
    out_dir: str,
    dataset: str,
    length: int = 20,
    stride: int | None = None,
    min_interactions: int = 5,
    seed: int = 0,
    prefix_max: int = 80,
    partition: str = "proportional",
    prefix_frac: float = 0.6,
    mid_frac: float = 0.2,
    tail_frac: float = 0.2,
    prefix_block: int = 60,
    tail_block: int = 20,
    user_split: str | None = None,
    val_frac: float | None = None,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    if dataset == "assist09":
        df = load_assist09(raw_path)
    elif dataset == "junyi":
        df = load_junyi_split(raw_path)
    else:
        raise ValueError(f"unknown dataset {dataset}")

    partition = (partition or "proportional").lower().strip()
    num_students_in_raw_log = int(df["user_id"].nunique())

    if partition == "fixed_counts":
        need = prefix_block + length + tail_block
        eff_min = max(min_interactions, need)
    elif partition in ("proportional", "sliding"):
        eff_min = max(5, int(min_interactions))
    else:
        raise ValueError(f"unknown partition {partition!r}")

    df = filter_students(df, min_interactions=eff_min)
    num_students_after_interaction_filter = int(df["user_id"].nunique())
    kc2idx = build_kc_vocab(df)
    K = len(kc2idx)

    if partition == "proportional":
        paths = extract_paths_proportional_log(
            df, kc2idx, length, prefix_frac=prefix_frac, mid_frac=mid_frac, tail_frac=tail_frac
        )
        prefix_pad_max = int(paths.pop("prefix_pad_max"))
        goal_seg_pad_max = int(paths.pop("goal_seg_pad_max"))
        eff_prefix_max = prefix_pad_max
    elif partition == "fixed_counts":
        paths = extract_paths_fixed_blocks(df, kc2idx, prefix_block, length, tail_block)
        prefix_pad_max = prefix_block
        goal_seg_pad_max = tail_block
        eff_prefix_max = prefix_block
    elif partition == "sliding":
        eff_stride = stride if stride is not None else max(1, length // 2)
        paths = extract_paths(df, kc2idx, length=length, stride=eff_stride, prefix_max=prefix_max)
        prefix_pad_max = prefix_max
        goal_seg_pad_max = 0
        eff_prefix_max = prefix_max
    else:
        raise ValueError(f"unknown partition {partition!r}")

    if user_split:
        vf = val_frac if val_frac is not None else 10.0 / 80.0
        splits = split_from_user_split(paths["user_ids"], user_split, seed=seed, val_frac=vf)
    else:
        splits = split_by_student(paths["user_ids"], seed=seed)

    torch.save(torch.from_numpy(paths["kc_paths"]).to(torch.long), os.path.join(out_dir, "kc_paths.pt"))
    torch.save(torch.from_numpy(paths["corr_paths"]).to(torch.long), os.path.join(out_dir, "corr_paths.pt"))
    torch.save(torch.from_numpy(paths["prefix_hist"]), os.path.join(out_dir, "prefix_hist.pt"))
    if paths.get("tail_kcs") is not None:
        torch.save(torch.from_numpy(paths["tail_kcs"]).to(torch.long), os.path.join(out_dir, "tail_kcs.pt"))
    elif os.path.isfile(os.path.join(out_dir, "tail_kcs.pt")):
        os.remove(os.path.join(out_dir, "tail_kcs.pt"))
    torch.save(torch.from_numpy(paths["user_ids"]), os.path.join(out_dir, "user_ids.pt"))
    for name in ("train_idx", "val_idx", "test_idx"):
        torch.save(torch.from_numpy(splits[name]), os.path.join(out_dir, f"{name}.pt"))

    meta: Dict = {
        "dataset": dataset,
        "representation": "attempt_level",
        "K": K,
        "L": length,
        "partition": partition,
        "prefix_max": eff_prefix_max,
        "prefix_pad_max": prefix_pad_max,
        "goal_seg_pad_max": goal_seg_pad_max,
        "num_paths": int(paths["kc_paths"].shape[0]),
        "num_students": int(np.unique(paths["user_ids"]).shape[0]),
        "num_students_in_raw_log": num_students_in_raw_log,
        "num_students_after_interaction_filter": num_students_after_interaction_filter,
        "min_interactions_effective": eff_min,
        "student_split": "7:1.5:1.5",
        "train_student_frac": TRAIN_STUDENT_FRAC,
        "val_student_frac": VAL_STUDENT_FRAC,
        "kc2idx": kc2idx,
        "rct_prefix_frac": 0.6,
        "rct_goal_tail_frac": 0.8,
        "mastery_threshold": 0.5,
    }
    if partition == "proportional":
        meta["log_prefix_frac"] = prefix_frac
        meta["log_mid_frac"] = mid_frac
        meta["log_tail_frac"] = tail_frac
    elif partition == "fixed_counts":
        meta["prefix_block"] = prefix_block
        meta["tail_block"] = tail_block
        bs = prefix_block + length + tail_block
        meta["block_size"] = bs
        meta["megablock_step"] = bs
    elif partition == "sliding":
        meta["stride"] = int(eff_stride)
    if user_split:
        meta["external_user_split"] = user_split
        meta["student_split"] = "canonical: test=canonical-test, val=val_frac of canonical-train"
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    df_out = df[["user_id", "ts", "kc_raw", "correct"]].copy()
    df_out["kc_idx"] = df_out["kc_raw"].map(kc2idx).astype(np.int32)
    df_out[["user_id", "ts", "kc_idx", "correct"]].to_parquet(
        os.path.join(out_dir, "interactions.parquet"), index=False
    )
    return meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["assist09", "junyi"], required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, default=20)
    ap.add_argument("--stride", type=int, default=None, help="sliding only: default max(1, length//2)")
    ap.add_argument("--min_interactions", type=int, default=5, help="min attempts per student (≥5; proportional/sliding)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix_max", type=int, default=80, help="sliding only: pad width for prefix_hist")
    ap.add_argument(
        "--partition",
        choices=["proportional", "sliding", "fixed_counts"],
        default="proportional",
        help="proportional: 0.6/0.2/0.2 of each student's full log; sliding: stride windows; fixed_counts: legacy fixed lengths",
    )
    ap.add_argument("--prefix-frac", type=float, default=0.6, dest="prefix_frac", help="proportional: log prefix fraction")
    ap.add_argument("--mid-frac", type=float, default=0.2, dest="mid_frac", help="proportional: mid (diffusion pool) fraction")
    ap.add_argument("--tail-frac", type=float, default=0.2, dest="tail_frac", help="proportional: goal tail fraction")
    ap.add_argument("--prefix_block", type=int, default=60, help="fixed_counts only")
    ap.add_argument("--tail_block", type=int, default=20, help="fixed_counts only")
    ap.add_argument("--user_split", default=None,
                    help="canonical student-split json {train_user_ids,test_user_ids} "
                         "(e.g. data_splits/<ds>/seed<S>/formats/split/user_split.json); "
                         "test=canonical test, val carved from canonical train")
    ap.add_argument("--val_frac", type=float, default=10.0 / 80.0,
                    help="fraction OF canonical-train students used as val (only with --user_split); "
                         "default 10/80 -> 70:10:20 over students")
    a = ap.parse_args()
    meta = preprocess(
        a.raw,
        a.out,
        a.dataset,
        a.length,
        a.stride,
        a.min_interactions,
        a.seed,
        prefix_max=a.prefix_max,
        partition=a.partition,
        prefix_frac=a.prefix_frac,
        mid_frac=a.mid_frac,
        tail_frac=a.tail_frac,
        prefix_block=a.prefix_block,
        tail_block=a.tail_block,
        user_split=a.user_split,
        val_frac=a.val_frac,
    )
    msg = (
        f"[preprocess] partition={meta['partition']} K={meta['K']} paths={meta['num_paths']} "
        f"students_in_paths={meta['num_students']} "
        f"(raw_log_students={meta['num_students_in_raw_log']} "
        f"after_min_interactions>={meta['min_interactions_effective']}: "
        f"{meta['num_students_after_interaction_filter']})"
    )
    if meta["partition"] == "proportional":
        msg += (
            f"  log_split={meta['log_prefix_frac']}:{meta['log_mid_frac']}:{meta['log_tail_frac']} "
            f"prefix_pad_max={meta['prefix_pad_max']} goal_seg_pad_max={meta['goal_seg_pad_max']}"
        )
    elif meta["partition"] == "fixed_counts":
        msg += (
            f"  megablock={meta['prefix_block']}+{meta['L']}+{meta['tail_block']}"
            f"={meta['megablock_step']} (fixed_counts; not sliding stride)"
        )
    else:
        msg += f"  stride={meta['stride']}"
    print(msg)
