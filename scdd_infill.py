"""SCDD span-infilling trainer for LPR learning paths.

Self-Correcting Discrete Diffusion (SCDD):

  * Forward q(x_t|x_0) is a 3-way mixture (clean / uniform / MASK):
        c_t           = B * t^a * (1-t)^b          (beta-shaped uniform-noise bump)
        clean_mass    = (1 - t) / (1 + c_t)
        uniform_mass  = c_t / (1 + c_t)
        absorbed_mass = 1 - clean_mass - uniform_mass
    i.e. it still ends at the absorbing state, but on the way tokens can also
    be corrupted to a *wrong unmasked* token.

  * Parameterization: NO carry-over. Only the MASK logit is forbidden; the
    model predicts a full x0 distribution at every position, so at inference
    an unmasked token may transition to another unmasked token (self-correction).

  * Loss: discrete-time (T = 1000) SCDD NELBO — a mask-unmasking term on
    masked positions and a correction term on unmasked positions —
    restricted to the INTER infill span by `attention_mask`.

Conditioning is unchanged:

    cond = [ DKT knowledge_state(LOG) | goal multi-hot(TGT) ]   (shape [B, 2K])

injected via the DiT's adaLN pathway (see models/dit.py `cond_map`).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import lightning as L
import torch
import torch.nn.functional as F

from models.dit import DIT
from models.ema import ExponentialMovingAverage
from noise_schedule import LogLinearNoise


@dataclass
class ScddSchedule:
    """SCDD forward-process marginal at time t (mixture of clean/uniform/MASK)."""
    clean_mass: torch.Tensor
    uniform_mass: torch.Tensor
    absorbed_mass: torch.Tensor
    gamma_t: torch.Tensor
    rho_t: torch.Tensor


def _sample_categorical(categorical_probs):
    categorical_probs = categorical_probs.to(torch.float64)
    gumbel_norm = (1e-10 - (torch.rand_like(categorical_probs) + 1e-10).log())
    return (categorical_probs / gumbel_norm).argmax(dim=-1)


class SCDDInfill(L.LightningModule):
    def __init__(self, config, vocab_size: int, mask_index: int,
                 inter_start=None, inter_end=None, inter_lo=None, inter_hi=None,
                 prereq_beta: float = 0.0, adj_pre_path: str | None = None):
        super().__init__()
        self.save_hyperparameters(ignore=[])
        self.cfg = config
        self.vocab_size = vocab_size
        self.mask_index = mask_index
        self.neg_infinity = -1_000_000.0

        self.diffusion = "scdd"
        self.parameterization = "scdd"
        self.T = 1000
        _fwd = getattr(config, "forward", None)
        self.scdd_max_ratio = float(getattr(_fwd, "ratio", 0.2) if _fwd is not None else 0.2)
        self.scdd_gamma_shape = float(getattr(_fwd, "gamma", 1.0) if _fwd is not None else 1.0)
        self.scdd_t_peak = float(getattr(_fwd, "t_peak", 0.5) if _fwd is not None else 0.5)
        _K = (vocab_size - 6) // 4
        self.inter_start = inter_start
        self.inter_end = inter_end
        self.inter_lo = inter_lo if inter_lo is not None else 2 * _K
        self.inter_hi = inter_hi if inter_hi is not None else 3 * _K
        self.time_conditioning = bool(config.time_conditioning)
        self.sampling_eps = float(config.training.sampling_eps)
        self.antithetic_sampling = bool(config.training.antithetic_sampling)

        self.backbone = DIT(config, vocab_size)
        self.noise = LogLinearNoise()

        self.prereq_beta = float(prereq_beta)
        if self.prereq_beta > 0 and adj_pre_path:
            a = torch.load(adj_pre_path, map_location="cpu")
            a = (a.to_dense() if a.is_sparse else a).float()
            a.fill_diagonal_(0)
            K_inter = self.inter_hi - self.inter_lo
            assert a.shape == (K_inter, K_inter), (a.shape, K_inter)
            self.register_buffer("adj_pre", a, persistent=False)
        else:
            self.adj_pre = None

        self.ema_decay = float(getattr(config.training, "ema", 0.0) or 0.0)
        self.ema = None
        self._pending_ema_state = None

    def on_fit_start(self):
        if self.ema_decay > 0 and self.ema is None:
            self.ema = ExponentialMovingAverage(
                self.backbone.parameters(), decay=self.ema_decay)
            self.ema.move_shadow_params_to_device(self.device)
            if self._pending_ema_state is not None:
                self.ema.load_state_dict(self._pending_ema_state)
                self.ema.move_shadow_params_to_device(self.device)
                self._pending_ema_state = None

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema is not None:
            self.ema.update(self.backbone.parameters())

    def on_validation_epoch_start(self):
        if self.ema is not None:
            self.ema.store(self.backbone.parameters())
            self.ema.copy_to(self.backbone.parameters())

    def on_validation_epoch_end(self):
        if self.ema is not None:
            self.ema.restore(self.backbone.parameters())

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint["ema"] = self.ema.state_dict()

    def on_load_checkpoint(self, checkpoint):
        self._pending_ema_state = checkpoint.get("ema", None)

    def _process_sigma(self, sigma):
        if sigma.ndim > 1:
            sigma = sigma.squeeze(-1)
        if not self.time_conditioning:
            sigma = torch.zeros_like(sigma)
        assert sigma.ndim == 1, sigma.shape
        return sigma

    def _subs_parameterization(self, logits, xt):
        logits[..., self.mask_index] += self.neg_infinity
        return logits.log_softmax(dim=-1)

    def _backbone_logits(self, x, sigma, cond=None):
        sigma = self._process_sigma(sigma)
        with torch.cuda.amp.autocast(dtype=torch.float32):
            return self.backbone(x, sigma, cond)

    def forward(self, x, sigma, cond=None):
        logits = self._backbone_logits(x, sigma, cond)
        return self._subs_parameterization(logits=logits, xt=x)

    def _sample_t(self, n):
        eps_t = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            eps_t = (eps_t / n + offset) % 1
        t = (1 - self.sampling_eps) * eps_t + self.sampling_eps
        t = (t * self.T).to(torch.int)
        t = t / self.T
        t = t + (1 / self.T)
        return t.clamp(0., 1. - 1e-4)

    def _get_scdd_schedule(self, t):
        """SCDD forward-process schedule (marginal masses at time t)."""
        a = self.scdd_gamma_shape * self.scdd_t_peak
        b = self.scdd_gamma_shape * (1 - self.scdd_t_peak)

        base_peak = (self.scdd_t_peak ** a) * ((1 - self.scdd_t_peak) ** b)
        B = (self.scdd_max_ratio / (1 - self.scdd_max_ratio)) / base_peak
        ct = B * torch.pow(t, a) * torch.pow(1 - t, b)

        clean_mass = (1 - t) / (1 + ct)
        uniform_mass = ct / (1 + ct)
        absorbed_mass = 1 - clean_mass - uniform_mass

        gamma_t = clean_mass + uniform_mass
        rho_t = clean_mass / gamma_t.clamp(min=1e-30)

        return ScddSchedule(
            clean_mass=clean_mass,
            uniform_mass=uniform_mass,
            absorbed_mass=absorbed_mass,
            gamma_t=gamma_t,
            rho_t=rho_t)

    def _q_xt(self, x, mask_chance, uniform_chance):
        """SCDD q(x_t|x_0): MASK w.p. mask_chance; a *different* INTER-concept
        token (uniform over [inter_lo, inter_hi), excluding x itself) w.p.
        uniform_chance.

        Args:
          x: (B, S) int tokens.
          mask_chance: (B,) = absorbed_mass_t
          uniform_chance: (B,) = (K_u - 1) * uniform_mass_t / K_u
        """
        mask_chance = mask_chance[:, None]
        uniform_chance = uniform_chance[:, None]

        random = torch.rand(*x.shape, device=x.device)
        mask_indices = random < mask_chance
        uniform_indices = (random < mask_chance + uniform_chance) & (random >= mask_chance)

        xt = torch.where(mask_indices, self.mask_index, x)

        uniform_probs = torch.zeros(
            (x.shape[0], x.shape[1], self.vocab_size), device=x.device)
        uniform_probs[:, :, self.inter_lo:self.inter_hi] = 1.0
        uniform_probs.scatter_(-1, x.unsqueeze(-1), 0.0)
        uniform_tokens = _sample_categorical(uniform_probs)

        xt = torch.where(uniform_indices, uniform_tokens, xt)
        return xt

    def _forward_pass_diffusion(self, x0, cond, attention_mask):
        t = self._sample_t(x0.shape[0])

        sigma, _ = self.noise(t)
        time_conditioning = sigma[:, None]
        protect = attention_mask == 0
        
        schedule_t = self._get_scdd_schedule(t)
        mask_chance = schedule_t.absorbed_mass
        K_u = self.inter_hi - self.inter_lo
        uniform_chance = (K_u - 1) * schedule_t.uniform_mass / K_u

        xt = self._q_xt(x0, mask_chance, uniform_chance)
        xt = torch.where(protect, x0, xt)
        raw_logits = self._backbone_logits(xt, time_conditioning, cond)
        model_output = self._subs_parameterization(raw_logits.clone(), xt)
        loss = self._scdd_loss(model_output, xt, x0, t)
        return loss, raw_logits, xt

    def _scdd_loss(self, model_output, xt, x0, t):
        """Discrete-time SCDD NELBO per position.

        model_output: (B, L, V) log-probabilities (SCDD parameterization).
        xt, x0: (B, L); t: (B,).
        Masked positions get the unmasking term; unmasked positions get the
        correction term (this is what trains self-correction).
        """
        dt = 1 / self.T
        s = t - dt

        schedule_t = self._get_scdd_schedule(t)
        schedule_s = self._get_scdd_schedule(s)

        gamma_t = schedule_t.gamma_t
        rho_t = schedule_t.rho_t
        gamma_s = schedule_s.gamma_t
        rho_s = schedule_s.rho_t

        rho_s_safe = rho_s.clamp(min=1e-30)
        clean_fraction_transition = rho_t / rho_s_safe
        uniform_fraction_transition = (rho_s - rho_t) / rho_s_safe

        lo, hi = self.inter_lo, self.inter_hi
        K_u = hi - lo
        mask_coeff = (gamma_s - gamma_t) / (1 - gamma_t)
        base = (1 - rho_s) / K_u

        log_p_theta = model_output
        log_rho_s = torch.log(rho_s.clamp(min=1e-30))

        base_is_zero = (base < 1e-30).all()

        log_term = log_rho_s[:, None, None] + log_p_theta
        if not base_is_zero:
            log_base = torch.log(base)
            with_base = torch.logaddexp(
                log_base[:, None, None].expand_as(log_term), log_term)
            support = torch.zeros(log_term.shape[-1], dtype=torch.bool, device=log_term.device)
            support[lo:hi] = True
            log_term = torch.where(support[None, None, :], with_base, log_term)

        sum_log = log_term[:, :, lo:hi].sum(dim=-1)
        log_at_x0 = log_term.gather(dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)

        mask_loss = -mask_coeff[:, None] * (
            base[:, None] * sum_log + rho_s[:, None] * log_at_x0)

        correction_loss = self._scdd_correction_loss(
            rho_t, rho_s, clean_fraction_transition, uniform_fraction_transition,
            x0, xt, model_output, log_term,
            sum_log, log_at_x0)

        flag = (xt == self.mask_index)
        loss = torch.where(flag, mask_loss, correction_loss)
        return loss * self.T

    def _scdd_correction_loss(self,
                              rho_t, rho_s,
                              clean_fraction_transition,
                              uniform_fraction_transition,
                              x0, x_t, model_output,
                              log_num,
                              sum_log_num_excl_mask,
                              log_num_x0):
        B, L, V = model_output.shape
        dtype = model_output.dtype
        K = self.inter_hi - self.inter_lo

        base_s = (1 - rho_s) / K
        base_t = (1 - rho_t) / K
        uniform_transition_per_token = uniform_fraction_transition / K

        log_num_xt = log_num.gather(dim=-1, index=x_t.unsqueeze(-1)).squeeze(-1)

        log_p_xt = model_output.gather(dim=-1, index=x_t.unsqueeze(-1)).squeeze(-1)

        base_t_is_zero = (base_t < 1e-30)
        if base_t_is_zero.all():
            log_denom_theta = torch.log(rho_t[:, None].clamp(min=1e-30)) + log_p_xt
        else:
            log_base = torch.log(base_t)
            if log_base.ndim == 1:
                log_base = log_base[:, None]
            log_clean_p = torch.log(rho_t[:, None].clamp(min=1e-30)) + log_p_xt
            log_denom_theta = torch.logaddexp(
                log_base.expand_as(log_clean_p),
                log_clean_p)

        sum_log_ratio = sum_log_num_excl_mask - K * log_denom_theta
        log_ratio_x0 = log_num_x0 - log_denom_theta
        log_ratio_xt = log_num_xt - log_denom_theta

        eq_xt_x0 = (x_t == x0).to(dtype)
        denom_x = (base_t[:, None] + rho_t[:, None] * eq_xt_x0)

        inv_denom_x = 1.0 / denom_x.clamp(min=1e-30)

        A = base_s[:, None]
        Bterm = rho_s[:, None]
        C = uniform_transition_per_token[:, None]
        Dterm = clean_fraction_transition[:, None]

        total = (A * C) * sum_log_ratio \
            + (Bterm * C) * log_ratio_x0 \
            + (A * Dterm) * log_ratio_xt \
            + (Bterm * Dterm * eq_xt_x0) * log_ratio_x0

        return -inv_denom_x * total

    def _loss(self, x0, attention_mask, cond):
        nelbo, raw_logits, xt = self._forward_pass_diffusion(x0, cond, attention_mask)
        nlls = nelbo * attention_mask
        count = attention_mask.sum()
        token_nll = nlls.sum() / count
        prereq = token_nll.new_zeros(())
        if self.prereq_beta > 0 and self.adj_pre is not None:
            prereq = self._prereq_penalty(raw_logits, x0)
        return token_nll, prereq

    def _prereq_penalty(self, raw_logits, x0):
        """Differentiable L1 prerequisite-ordering penalty: for each INTER slot, the
        expected number of its prerequisites not yet placed at an earlier slot or in
        the LOG history, under the predicted concept distribution."""
        s, e = self.inter_start, self.inter_end
        lo, hi = self.inter_lo, self.inter_hi
        K = hi - lo
        p_pred = raw_logits[:, s:e, lo:hi].float().softmax(dim=-1)
        valid = (x0[:, s:e] >= lo) & (x0[:, s:e] < hi)
        log_has = x0.new_zeros(x0.shape[0], K, dtype=p_pred.dtype)
        log_has.scatter_add_(1, (x0 // 2).clamp(0, K - 1), (x0 < lo).to(p_pred.dtype))
        log_has = log_has.clamp(max=1.0)
        pp = p_pred * valid.unsqueeze(-1)
        later = pp.sum(dim=1, keepdim=True) - pp.cumsum(dim=1)
        later = later * (1.0 - log_has).unsqueeze(1)
        deficit = later @ self.adj_pre.to(later.dtype)
        missing = (pp * deficit).sum(dim=-1)
        return missing.sum(dim=1).mean()

    def training_step(self, batch, batch_idx):
        token_nll, prereq = self._loss(batch["input_ids"], batch["attention_mask"], batch["cond"])
        loss = token_nll + self.prereq_beta * prereq
        bs = batch["input_ids"].shape[0]
        self.log("train/loss", loss, prog_bar=True, on_step=True, batch_size=bs)
        self.log("train/nll", token_nll, on_step=True, batch_size=bs)
        if self.prereq_beta > 0:
            self.log("train/prereq", prereq, prog_bar=True, on_step=True, batch_size=bs)
        return loss

    def validation_step(self, batch, batch_idx):
        token_nll, prereq = self._loss(batch["input_ids"], batch["attention_mask"], batch["cond"])
        bs = batch["input_ids"].shape[0]
        self.log("val/loss", token_nll, prog_bar=True, on_epoch=True, batch_size=bs)
        if self.prereq_beta > 0:
            self.log("val/prereq", prereq, on_epoch=True, batch_size=bs)
        return token_nll

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.backbone.parameters(),
            lr=float(self.cfg.optim.lr),
            weight_decay=float(getattr(self.cfg.optim, "weight_decay", 0.0)),
            betas=(0.9, 0.999),
        )
        warmup = int(getattr(self.cfg.lr_scheduler, "num_warmup_steps", 2500))

        def lr_lambda(step):
            return min(1.0, (step + 1) / max(1, warmup))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step"},
        }
