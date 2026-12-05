"""Build prerequisite + similarity graphs and topological order from
per-interaction data produced by data_utils.dataset.preprocess.

Outputs live in `<out_dir>/graphs/`:
    adj_pre.pt        sparse FloatTensor [K,K]  (a → b)
    adj_sim.pt        sparse FloatTensor [K,K]  (symmetric, no self)
    topo_order.pt     LongTensor [K]            (0 = most foundational)
    kc_difficulty.pt  FloatTensor [K]
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch



def _student_first_index(df: pd.DataFrame) -> pd.DataFrame:
    """Per student, get the first occurrence index of each KC."""
    df = df.sort_values(["user_id", "ts"]).copy()
    df["seq_idx"] = df.groupby("user_id").cumcount()
    first = (
        df.groupby(["user_id", "kc_idx"], sort=False)["seq_idx"]
        .min()
        .reset_index(name="first_idx")
    )
    return first


def _student_kc_mastery(df: pd.DataFrame) -> pd.DataFrame:
    """Per (student, kc), correctness rate on first 50% of attempts.
    Used as a coarse proxy for 'mastery'."""
    df = df.sort_values(["user_id", "ts"]).copy()
    df["seq_in_kc"] = df.groupby(["user_id", "kc_idx"]).cumcount()
    counts = df.groupby(["user_id", "kc_idx"]).size().rename("n").reset_index()
    df = df.merge(counts, on=["user_id", "kc_idx"], how="left")
    df["half_cut"] = (df["n"] / 2.0).clip(lower=1)
    early = df[df["seq_in_kc"] < df["half_cut"]]
    mastery = early.groupby(["user_id", "kc_idx"])["correct"].mean().rename("mastery").reset_index()
    return mastery


def build_prerequisite_graph(
    df: pd.DataFrame,
    K: int,
    before_thresh: float = 0.70,
    corr_thresh: float = 0.20,
    min_common_students: int = 20,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Heuristic prereq graph A→B if:
      (1) frac of students who see A before B (among those who see both) >= before_thresh
      (2) point-biserial corr(mastery_A, correct on B) >= corr_thresh
    Returns:
      adj  sparse [K,K] {0,1}
      edge_scores dense [K,K] float (combined score, used for tie-break / cycle breaking)
    """
    first = _student_first_index(df)
    pivot = first.pivot(index="user_id", columns="kc_idx", values="first_idx")
    pivot = pivot.reindex(columns=range(K))
    seen = ~pivot.isna()
    fi = pivot.to_numpy(dtype=np.float64)
    seen_np = seen.to_numpy()

    U = fi.shape[0]
    before = np.zeros((K, K), dtype=np.int32)
    common = np.zeros((K, K), dtype=np.int32)
    for u in range(U):
        idxs = np.where(seen_np[u])[0]
        if len(idxs) < 2:
            continue
        vals = fi[u, idxs]
        less = vals[:, None] < vals[None, :]
        before[np.ix_(idxs, idxs)] += less.astype(np.int32)
        common[np.ix_(idxs, idxs)] += 1
    np.fill_diagonal(common, 0)
    before_rate = np.where(common >= min_common_students, before / np.maximum(common, 1), 0.0)

    mastery = _student_kc_mastery(df)
    user_index = {u: i for i, u in enumerate(mastery["user_id"].unique())}
    kc_arr = mastery["kc_idx"].astype(int).to_numpy()
    u_arr = mastery["user_id"].map(user_index).to_numpy()
    m_arr = mastery["mastery"].to_numpy()
    U2 = len(user_index)
    M = np.full((U2, K), np.nan, dtype=np.float64)
    M[u_arr, kc_arr] = m_arr

    overall = df.groupby(["user_id", "kc_idx"])["correct"].mean().reset_index()
    o_u = overall["user_id"].map(user_index).to_numpy()
    o_k = overall["kc_idx"].astype(int).to_numpy()
    o_v = overall["correct"].to_numpy()
    O = np.full((U2, K), np.nan, dtype=np.float64)
    O[o_u, o_k] = o_v

    edge_score = np.zeros((K, K), dtype=np.float32)
    for a in range(K):
        ma = M[:, a]
        mask_a = ~np.isnan(ma)
        if mask_a.sum() < min_common_students:
            continue
        ma_v = ma[mask_a]
        for b in range(K):
            if a == b:
                continue
            ob = O[mask_a, b]
            mask_b = ~np.isnan(ob)
            n = int(mask_b.sum())
            if n < min_common_students:
                continue
            x = ma_v[mask_b]
            y = ob[mask_b]
            sx = x.std()
            sy = y.std()
            if sx < 1e-6 or sy < 1e-6:
                continue
            corr = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))
            score = corr * before_rate[a, b]
            if before_rate[a, b] >= before_thresh and corr >= corr_thresh:
                edge_score[a, b] = max(score, 1e-6)

    adj = (edge_score > 0).astype(np.float32)
    return _dense_to_sparse(adj), edge_score


def build_similarity_graph(
    df: pd.DataFrame, K: int, top_k: int = 10
) -> torch.Tensor:
    """Cosine similarity on student-KC co-occurrence vectors, keep top-k per node."""
    co = (
        df.groupby(["user_id", "kc_idx"]).size().rename("n").reset_index()
    )
    user_index = {u: i for i, u in enumerate(co["user_id"].unique())}
    rows = co["user_id"].map(user_index).to_numpy()
    cols = co["kc_idx"].astype(int).to_numpy()
    vals = co["n"].astype(np.float32).to_numpy()
    U = len(user_index)
    M = np.zeros((U, K), dtype=np.float32)
    M[rows, cols] = vals
    norms = np.linalg.norm(M, axis=0) + 1e-8
    Mn = M / norms[None, :]
    sim = Mn.T @ Mn
    np.fill_diagonal(sim, 0.0)
    adj = np.zeros_like(sim)
    topk_idx = np.argpartition(-sim, kth=top_k, axis=1)[:, :top_k]
    for i in range(K):
        for j in topk_idx[i]:
            if sim[i, j] <= 0:
                continue
            adj[i, j] = sim[i, j]
            adj[j, i] = sim[i, j]
    return _dense_to_sparse(adj.astype(np.float32))



def topological_order(
    adj_pre_dense: np.ndarray, edge_score: np.ndarray
) -> Tuple[List[int], np.ndarray]:
    """Kahn's algorithm; on remaining cycle, drop the edge with the lowest edge_score.

    adj_pre_dense[a, b] == 1 means a is a prereq of b (edge a -> b).
    Returns:
      order: list[int]  — index 0 = most foundational
      A_acyclic: ndarray [K,K] — pruned adjacency consistent with `order`
    """
    A = adj_pre_dense.copy()
    K = A.shape[0]
    A_live = A.copy()
    order: List[int] = []
    seen_mask = np.zeros(K, dtype=bool)
    while True:
        indeg = A_live.sum(axis=0)
        indeg = np.where(seen_mask, np.inf, indeg)
        roots = np.where(indeg == 0)[0]
        if len(roots) == 0:
            remaining = np.where(~seen_mask)[0]
            if len(remaining) == 0:
                break
            sub = np.ix_(remaining, remaining)
            scores = edge_score[sub] * A_live[sub]
            scores = np.where(scores > 0, scores, np.inf)
            if not np.isfinite(scores).any():
                order.extend(remaining.tolist())
                seen_mask[remaining] = True
                break
            flat = int(np.argmin(scores))
            ra = remaining[flat // len(remaining)]
            rb = remaining[flat % len(remaining)]
            A_live[ra, rb] = 0.0
            A[ra, rb] = 0.0
            continue
        n = int(roots.min())
        order.append(n)
        seen_mask[n] = True
        A_live[n, :] = 0.0
        if len(order) == K:
            break
    missing = [i for i in range(K) if not seen_mask[i]]
    order.extend(missing)
    return order, A


def _dense_to_sparse(dense: np.ndarray) -> torch.Tensor:
    coo = np.argwhere(dense > 0)
    if coo.size == 0:
        idx = torch.empty(2, 0, dtype=torch.long)
        vals = torch.empty(0)
    else:
        idx = torch.from_numpy(coo.T).long()
        vals = torch.from_numpy(dense[coo[:, 0], coo[:, 1]]).float()
    return torch.sparse_coo_tensor(idx, vals, size=dense.shape).coalesce()



def build_all(processed_dir: str, out_dir: str) -> Dict:
    with open(os.path.join(processed_dir, "meta.json")) as f:
        meta = json.load(f)
    K = int(meta["K"])
    df = pd.read_parquet(os.path.join(processed_dir, "interactions.parquet"))
    df["kc_idx"] = df["kc_idx"].astype(int)
    df["correct"] = df["correct"].astype(int)

    os.makedirs(out_dir, exist_ok=True)
    print(f"[build_graph] K={K} interactions={len(df)}")

    print("[build_graph] prerequisite graph …")
    adj_pre, edge_score = build_prerequisite_graph(df, K)

    print("[build_graph] similarity graph …")
    adj_sim = build_similarity_graph(df, K, top_k=10)

    pre_dense_raw = adj_pre.to_dense().numpy()
    print(f"[build_graph]   raw prereq edges = {int((pre_dense_raw > 0).sum())}")

    topo, pre_dense = topological_order(pre_dense_raw, edge_score)
    adj_pre = _dense_to_sparse(pre_dense.astype(np.float32))
    print(f"[build_graph]   acyclic prereq edges = {int((pre_dense > 0).sum())}")

    diff = df.groupby("kc_idx")["correct"].apply(lambda s: 1.0 - s.mean()).reindex(range(K), fill_value=0.5)
    difficulty = torch.tensor(diff.to_numpy(), dtype=torch.float32)

    torch.save(adj_pre, os.path.join(out_dir, "adj_pre.pt"))
    torch.save(adj_sim, os.path.join(out_dir, "adj_sim.pt"))
    torch.save(torch.tensor(topo, dtype=torch.long), os.path.join(out_dir, "topo_order.pt"))
    torch.save(difficulty, os.path.join(out_dir, "kc_difficulty.pt"))
    torch.save(torch.from_numpy(edge_score), os.path.join(out_dir, "edge_score.pt"))

    stats = {
        "K": K,
        "prereq_edges_raw": int((pre_dense_raw > 0).sum()),
        "prereq_edges": int((pre_dense > 0).sum()),
        "sim_edges_directed": int(adj_sim._nnz()),
    }
    with open(os.path.join(out_dir, "graph_stats.json"), "w") as f:
        json.dump(stats, f)
    print(f"[build_graph] done. {stats}")
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build_all(a.processed, a.out)
