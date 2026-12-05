"""Generate learning paths from a trained LPR-Diff model with personalized
guidance (default: eta=10, gamma=20) and report E_p, ZPD-Cov, Prereq-Aware.

Example:
    python generate.py --model_dir outputs/junyi_L20/s0 --config configs/default.yaml
"""
import argparse, json, os, sys, time
import warnings; warnings.filterwarnings("ignore", category=FutureWarning)
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.lpr_tokenizer import LPRTokenizer
from data.lpr_dataset import load_dkt, build_cond
from utils import load_model, ep_metric
from sample import sample_guidance_with_sc_and_edu
from reward import gain_reward
from graph_utils import prereq_violation, prereq_aware_metric

N_TEST = 1000            # eval students per dataset: subsample large test sets down, resample small ones up to this
TEST_SAMPLE_SEED = 1234


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="dir with model_config.json (+ ckpt)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--processed_dir", default=None, help="override model_config's processed_dir")
    ap.add_argument("--dkt_dir", default=None, help="override guidance/eval DKT dir")
    ap.add_argument("--out", default=None, help="write metrics json here (default: <model_dir>/generate_metrics.json)")
    for k in ("eta", "gamma", "mastered_penalty", "zpd_low", "zpd_high"):
        ap.add_argument(f"--{k}", type=float, default=None)
    for k in ("total_steps", "guide_topk", "guidance_freq"):
        ap.add_argument(f"--{k}", type=int, default=None)
    a = ap.parse_args()

    cfg = OmegaConf.load(a.config)
    s = cfg.sample
    for k in ("eta", "gamma", "mastered_penalty", "zpd_low", "zpd_high",
              "total_steps", "guide_topk", "guidance_freq"):
        v = getattr(a, k)
        if v is not None:
            s[k] = v
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mc = json.load(open(os.path.join(a.model_dir, "model_config.json")))
    processed_dir = a.processed_dir or mc["processed_dir"]
    dkt_dir = a.dkt_dir or mc["dkt_dir"]
    meta = json.load(open(os.path.join(processed_dir, "meta.json")))
    K = mc["K"]
    tok = LPRTokenizer(K=K, L_LOG=int(meta.get("prefix_block", meta.get("prefix_pad_max"))),
                       L_INTER=mc["L_INTER"], L_TGT=int(meta.get("tail_block", meta.get("goal_seg_pad_max"))))

    dkt, _ = load_dkt(dkt_dir, device=str(device)); dkt = dkt.to(device).eval()
    model = load_model(mc, mc["best_ckpt"], device).eval()

    pref = torch.load(f"{processed_dir}/prefix_hist.pt").long().to(device)
    tail = torch.load(f"{processed_dir}/tail_kcs.pt").long().to(device)
    tidx = torch.load(f"{processed_dir}/test_idx.pt").long()
    n_target = N_TEST
    if n_target > 0 and tidx.numel() != n_target:
        g = torch.Generator().manual_seed(TEST_SAMPLE_SEED)
        if tidx.numel() > n_target:            # large test set: subsample down (without replacement)
            tidx = tidx[torch.randperm(tidx.numel(), generator=g)[:n_target]]
        else:                                  # small test set: keep all, resample the rest up to n_target
            fill = tidx[torch.randint(tidx.numel(), (n_target - tidx.numel(),), generator=g)]
            tidx = torch.cat([tidx, fill])
    pref, tail = pref[tidx], tail[tidx]; lkc = pref[..., 0].to(device)
    ap_path = os.path.join(processed_dir, "graphs", "adj_pre.pt")
    adj = None
    if os.path.exists(ap_path):
        aa = torch.load(ap_path); adj = (aa.to_dense() if aa.is_sparse else aa).float().to(device); adj.fill_diagonal_(0)

    print(f"[generate] {processed_dir}  N_test={pref.shape[0]}  "
          f"eta={s.eta} gamma={s.gamma} steps={s.total_steps} topk={s.guide_topk} "
          f"mp={s.mastered_penalty} zpd=[{s.zpd_low},{s.zpd_high}] grad_approx={s.grad_approx}")

    CHUNK = 32
    t0 = time.time(); gens = []
    cond = build_cond(dkt, pref, tail, K, device=str(device)).to(device)
    torch.manual_seed(int(cfg.train.seed))
    for i in range(0, pref.shape[0], CHUNK):
        e = slice(i, min(i + CHUNK, pref.shape[0]))
        gens.append(sample_guidance_with_sc_and_edu(
            model, tok, dkt, cond[e], pref[e], tail[e],
            total_steps=int(s.total_steps), gamma=float(s.gamma), guide_topk=int(s.guide_topk),
            guidance_freq=int(s.guidance_freq), reward_fn=gain_reward,
            mastered_penalty=float(s.mastered_penalty), eta=float(s.eta),
            zpd_low=float(s.zpd_low), zpd_high=float(s.zpd_high), grad_approx=bool(s.grad_approx)))
    gen = torch.cat(gens)

    ep = ep_metric(dkt, pref, gen, tail)[0]
    with torch.no_grad():
        p_at = dkt.simulate_path_states(pref, gen)[:, :gen.shape[1], :].gather(-1, gen.unsqueeze(-1)).squeeze(-1)
    zpd_cov = ((p_at >= float(s.zpd_low)) & (p_at <= float(s.zpd_high))).float().mean().item()
    aware = prereq_aware_metric(gen, adj, lkc, K) if adj is not None else float("nan")
    viol = prereq_violation(gen, adj, lkc, K) if adj is not None else float("nan")

    res = {"E_p": round(ep, 3), "ZPD_Cov": round(zpd_cov, 3),
           "Prereq_Aware": round(aware, 4), "prereq_viol": round(viol, 4),
           "n_test": int(pref.shape[0]), "sample": OmegaConf.to_container(s)}
    print(f"[generate] E_p={ep:.2f}  ZPD-Cov={zpd_cov:.3f}  Prereq-Aware={aware:.3f}  "
          f"viol={viol:.3f}  ({time.time()-t0:.1f}s)")
    out = a.out or os.path.join(a.model_dir, "generate_metrics.json")
    json.dump(res, open(out, "w"), indent=2)
    print(f"[generate] wrote {out}")


if __name__ == "__main__":
    main()
