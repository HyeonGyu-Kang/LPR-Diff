"""SCDD self-correcting reverse-process sampler with reward + ZPD guidance."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from reward import gain_reward
from data.lpr_dataset import build_sequences

_PREDICTOR_MAX_BATCH = 512


def _build_ids(tok, kc, prefix_hist, goal):
    ids, _ = build_sequences(tok, kc.cpu(), prefix_hist.cpu(), goal.cpu())
    return ids

def _noise_levels(model, t_scalar, dt, device, B):
    t = t_scalar * torch.ones(B, 1, device=device)
    sig_t = model.noise.total_noise(t).squeeze(-1)
    sig_s = model.noise.total_noise(t - dt).squeeze(-1)
    return sig_t, (1 - torch.exp(-sig_t))[:, None, None], (1 - torch.exp(-sig_s))[:, None, None]

def get_xt(input_ids, tok):
    """Clean LOG/TGT/specials, INTER span -> [MASK]."""
    xt = input_ids.clone()
    xt[:, tok.inter_start:tok.inter_end] = tok.mask_token_id
    return xt

def _soft_dkt_gain(dkt, prefix, soft_path, goal_kcs):
    """Differentiable soft-path surrogate of gain_reward, for first-order (Taylor)
    guidance. ``soft_path``: [B, L, K] probabilities over concepts per INTER position.
    Walks the DKT-LSTM with the EXPECTED concept embedding (soft_path @ kc_emb) and a
    SOFT correctness embedding (predicted P(correct) interpolating the 0/1 correctness
    embeddings, replacing the non-differentiable ``p>=0.5`` outcome), and returns the
    goal-averaged mastery gain [B]. Gradients flow to ``soft_path``; DKT params are frozen.
    """
    K = dkt.K
    before = dkt.encode_state(prefix)
    h, c, state = dkt._init_hidden(prefix)
    Kw = dkt.kc_emb.weight[:K]
    ce = dkt.corr_emb.weight
    for t in range(soft_path.shape[1]):
        p_t = soft_path[:, t, :]
        kc_e = p_t @ Kw
        p_correct = (state * p_t).sum(-1, keepdim=True)
        corr_e = p_correct * ce[1] + (1 - p_correct) * ce[0]
        x = torch.cat([kc_e, corr_e], dim=-1).unsqueeze(1)
        out, (h, c) = dkt.lstm(x, (h, c))
        state = torch.sigmoid(dkt.head(out.squeeze(1)))
    gain = state - before
    mask = (goal_kcs >= 0).float()
    g = torch.gather(gain, 1, goal_kcs.clamp(min=0))
    return (g * mask).sum(1) / mask.sum(1).clamp(min=1)


@torch.no_grad()
def _predictor_ratio(model, tok, dkt, cond, prefix, tail, xt, sig_t,
                     x0, r_base, status, cand_tok, x_theta_c,
                     reward_fn, gamma, grad_approx=False):
    B, Lin, k = cand_tok.shape
    dev = xt.device
    start_idx, end_idx = tok.inter_start, tok.inter_end
    io, K = tok.INTER_OFFSET, tok.K

    if grad_approx:
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            soft = F.one_hot(x0, K).to(torch.float32)
            soft.requires_grad_(True)
            gain = _soft_dkt_gain(dkt, prefix, soft, tail)
            grad, = torch.autograd.grad(gain.sum(), soft)
        grad_x0 = grad.gather(-1, x0.unsqueeze(-1))
        reward = r_base[:, None, None] + (grad - grad_x0)
        g = torch.exp(reward.gather(-1, cand_tok) * gamma)
        return torch.where(status[:, :, None], g, torch.ones_like(g))

    Nrep = Lin * k

    pos_rep    = torch.arange(Lin, device=dev).repeat_interleave(k).repeat(B)
    cand_flat  = cand_tok.reshape(-1)
    status_rep = status[:, :, None].expand(B, Lin, k).reshape(-1)

    xt_rep = xt.repeat_interleave(Nrep, dim=0).clone()
    col = (start_idx + pos_rep)[:, None]
    new_val = torch.where(status_rep[:, None], io + cand_flat[:, None], xt_rep.gather(1, col))
    xt_rep.scatter_(1, col, new_val)

    cond_rep, sig_rep, pref_rep, tail_rep = (
        z.repeat_interleave(Nrep, dim=0) for z in (cond, sig_t, prefix, tail))

    N = xt_rep.shape[0]
    mb = max(1, int(_PREDICTOR_MAX_BATCH))
    rew_chunks = []
    for s in range(0, N, mb):
        sl = slice(s, min(s + mb, N))
        log_x = model.forward(xt_rep[sl], sig_rep[sl], cond=cond_rep[sl])
        x0_hat = log_x[:, start_idx:end_idx, io:io + K].argmax(-1)
        rew_chunks.append(reward_fn(dkt, pref_rep[sl], x0_hat, tail_rep[sl]))
    x0_hat_reward = torch.cat(rew_chunks, dim=0)
    weighted_reward = torch.exp(x0_hat_reward * gamma)
    g = weighted_reward.view(B, Lin, k)
    return torch.where(status[:, :, None], g, torch.ones_like(g))


def _zpd_score(p: torch.Tensor, zpd_low: float, zpd_high: float,
               mastered_penalty: float) -> torch.Tensor:
    """Per-KC ZPD / productive-budget factor (prob-space, in (0, 1]).

      p > zpd_high  (already mastered) -> exp(-mastered_penalty)
      p < zpd_low   (too hard)         -> p / zpd_low
      otherwise (productive band)      -> 1
    """
    p = p.clamp(0.0, 1.0)
    score = torch.ones_like(p)
    score = torch.where(p > zpd_high,
                        torch.exp(torch.full_like(p, -float(mastered_penalty))), score)
    score = torch.where(p < zpd_low, (p / zpd_low).clamp(min=1e-8), score)
    return score


@torch.no_grad()
def _scdd_posterior(model, x_t, x_theta, eff_t, eff_s):
    """SCDD reverse posterior p(x_s | x_t, x_theta) — ports the reference
    `_scdd_update` transition math (no carry-over).

    Args:
      x_t: (B, L) current tokens; x_theta: (B, L, V) x0 probabilities;
      eff_t/eff_s: (B,) effective times 1 - exp(-sigma) at t and s = t - dt.
    Returns: (B, L, V) per-position categorical probs over x_s.
    """
    V = model.vocab_size
    sch_t = model._get_scdd_schedule(eff_t)
    sch_s = model._get_scdd_schedule(eff_s)

    clean_transition = sch_t.clean_mass / sch_s.clean_mass
    uniform_transition = sch_t.gamma_t / sch_s.gamma_t - clean_transition
    absorbing_transition = 1 - clean_transition - uniform_transition

    p_xt = torch.gather(x_theta, -1, x_t.unsqueeze(-1))

    K_u = model.inter_hi - model.inter_lo
    u = torch.zeros(V, device=x_theta.device, dtype=x_theta.dtype)
    u[model.inter_lo:model.inter_hi] = 1.0 / K_u
    u_xt = u[x_t].unsqueeze(-1)

    denominator = (sch_t.uniform_mass[:, None, None] * u_xt
                   + sch_t.clean_mass[:, None, None] * p_xt).clamp(min=1e-30)
    numerator = sch_s.clean_mass[:, None, None] * uniform_transition[:, None, None] * u_xt * x_theta \
        + sch_s.uniform_mass[:, None, None] * uniform_transition[:, None, None] * u_xt * u[None, None, :]
    add_x = sch_s.clean_mass[:, None, None] * clean_transition[:, None, None] * p_xt \
        + clean_transition[:, None, None] * sch_s.uniform_mass[:, None, None] * u_xt
    numerator = numerator.scatter_add(-1, x_t.unsqueeze(-1), add_x)
    numerator[:, :, model.mask_index] = 0.0
    correct_probs = numerator / denominator

    mask_nonabsorbed_coeff = absorbing_transition / sch_t.absorbed_mass
    mask_probs = mask_nonabsorbed_coeff[:, None, None] * sch_s.uniform_mass[:, None, None] * u[None, None, :] \
        + (mask_nonabsorbed_coeff[:, None, None] * sch_s.clean_mass[:, None, None]) * x_theta
    mask_probs[:, :, model.mask_index] = (sch_s.absorbed_mass / sch_t.absorbed_mass)[:, None]

    copy_flag = (x_t != model.mask_index)
    return torch.where(copy_flag.unsqueeze(-1), correct_probs, mask_probs)


@torch.no_grad()
def _xt_to_path(model, tok, x_t, cond, eps):
    """x_t's INTER span -> concept ids [B, Lin]; leftover MASK / out-of-range
    slots are filled from a final x0 prediction."""
    B = x_t.shape[0]
    s_idx, e_idx = tok.inter_start, tok.inter_end
    lo, hi = model.inter_lo, model.inter_hi
    span = x_t[:, s_idx:e_idx]
    invalid = (span < lo) | (span >= hi)
    path = (span - lo).clamp(min=0, max=hi - lo - 1)
    if invalid.any():
        sigma = model.noise.total_noise(eps * torch.ones(B, 1, device=x_t.device)).squeeze(-1)
        fill = model.forward(x_t, sigma, cond=cond)[:, s_idx:e_idx, lo:hi].argmax(-1)
        path = torch.where(invalid, fill, path)
    return path


@torch.no_grad()
def sample_guidance_with_sc_and_edu(model, tok, dkt, cond, prefix, tail, total_steps=128, gamma=0.05,
                             guide_topk=16, guidance_freq=1, eps=1e-5,
                             reward_fn=gain_reward, guided=True,
                             zpd_low=0.60, zpd_high=0.85, mastered_penalty=2.0, eta=2.0, grad_approx=False):
    """SCDD self-correcting reverse process with reward + ZPD guidance: each step
    resamples all INTER positions from the SCDD posterior, tilted by the ZPD factor
    (exponent `eta`) and the predictor reward ratio (temperature `gamma`;
    grad_approx=True scores all K via a first-order Taylor step). Returns path [B, L]."""
    model.eval()
    device = prefix.device
    B = prefix.shape[0]
    start_idx, end_idx = tok.inter_start, tok.inter_end
    length = end_idx - start_idx
    K = tok.K
    inter_lo, inter_hi = model.inter_lo, model.inter_hi
    topk = min(guide_topk, K)

    dummy = torch.zeros(B, length, dtype=torch.long)
    raw_xt = _build_ids(tok, dummy, prefix, tail)
    raw_ids = raw_xt.to(device)
    x_t = get_xt(raw_xt, tok).to(device)
    protect = torch.ones_like(x_t, dtype=torch.bool)
    protect[:, start_idx:end_idx] = False

    ts = torch.linspace(1, eps, total_steps + 1, device=device)
    dt = (1 - eps) / total_steps
    for i in tqdm(range(total_steps), desc="edu-guidance-sc sampling", leave=False):
        sig_t, move_t, move_s = _noise_levels(model, ts[i], dt, device, B)
        log_x_theta = model.forward(x_t, sig_t, cond=cond)
        x_theta = log_x_theta.exp().float()
        x0 = log_x_theta[:, start_idx:end_idx, inter_lo:inter_hi].argmax(-1)

        status = x_t[:, start_idx:end_idx] == model.mask_index

        q_s_t = _scdd_posterior(model, x_t, x_theta, move_t[:, 0, 0], move_s[:, 0, 0])

        if guided and ((i % guidance_freq) == 0):
            x_theta_valid = x_theta[:, start_idx:end_idx, inter_lo:inter_hi]
            p_pre = dkt.simulate_path_states(prefix, x0)[:, :length, :]
            zpd_full = _zpd_score(p_pre, zpd_low, zpd_high,
                                  mastered_penalty).clamp(min=1e-8) ** eta

            if grad_approx:
                candidates = torch.arange(K, device=device)[None, None, :].expand(B, length, K)
            else:
                candidates = (x_theta_valid * zpd_full).topk(topk, dim=-1).indices

            x0_hat_reward = reward_fn(dkt, prefix, x0, tail)
            g = _predictor_ratio(model, tok, dkt, cond, prefix, tail, x_t, sig_t,
                                 x0, x0_hat_reward, torch.ones_like(status), candidates, x_theta_valid,
                                 reward_fn, gamma, grad_approx=grad_approx)

            sl = slice(inter_lo, inter_lo + K)
            q_s_t[:, start_idx:end_idx, sl] = q_s_t[:, start_idx:end_idx, sl] * zpd_full
            G = torch.ones(B, length, K, device=device)
            G.scatter_(-1, candidates, g)
            q_s_t[:, start_idx:end_idx, sl] = q_s_t[:, start_idx:end_idx, sl] * G

        gumbel_norm = (1e-10 - (torch.rand_like(q_s_t) + 1e-10).log())
        x_s = (q_s_t / gumbel_norm).argmax(dim=-1)
        x_t = torch.where(protect, raw_ids, x_s)

    return _xt_to_path(model, tok, x_t, cond, eps)
