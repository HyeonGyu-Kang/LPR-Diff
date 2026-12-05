"""One-shot preprocessing for a dataset: user split -> length-L episodes -> KC graph.

    python preprocess/run.py --dataset junyi    --raw raw/junyi_ProblemLog_for_PSLC.txt --L 20
    python preprocess/run.py --dataset assist09 --raw raw/skill_builder_data.csv        --L 20

Produces data/processed/<dataset>_L<L>_seed<seed>/ (episode tensors + graphs), ready for
DKT and SCDD training.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["junyi", "assist09"], required=True)
    ap.add_argument("--raw", required=True, help="raw interactions file (junyi TSV / assist09 CSV)")
    ap.add_argument("--L", type=int, default=20, help="learning-path length (INTER slots)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="processed dir (default data/processed/<ds>_L<L>_seed<seed>)")
    ap.add_argument("--prefix_block", type=int, default=60)
    ap.add_argument("--tail_block", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="rebuild the user split even if it exists")
    a = ap.parse_args()

    py = sys.executable
    splits_root = f"data_splits/{a.dataset}"
    split_dir = f"{splits_root}/seed{a.seed}"
    out = a.out or f"data/processed/{a.dataset}_L{a.L}_seed{a.seed}"

    # 1) student-level train/test split (dataset-independent; skip if already built)
    if a.force or not os.path.exists(f"{split_dir}/interactions.csv"):
        rawflag = "--tsv" if a.dataset == "junyi" else "--csv"
        run([py, os.path.join(HERE, f"build_{a.dataset}_split.py"),
             rawflag, a.raw, "--out-root", splits_root, "--seed", a.seed, "--force"])

    # 2) length-L episodes (fixed prefix/tail blocks, honoring the canonical split)
    run([py, os.path.join(HERE, "build_episodes.py"),
         "--dataset", a.dataset, "--raw", f"{split_dir}/interactions.csv",
         "--user_split", f"{split_dir}/formats/split/user_split.json",
         "--out", out, "--length", a.L, "--seed", a.seed, "--partition", "fixed_counts",
         "--prefix_block", a.prefix_block, "--tail_block", a.tail_block])

    # 3) KC similarity / prerequisite graphs
    run([py, os.path.join(HERE, "build_graph.py"), "--processed", out, "--out", f"{out}/graphs"])
    print(f"[preprocess] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
