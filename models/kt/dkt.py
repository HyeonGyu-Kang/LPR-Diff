"""DKT backbone: LSTM over (KC, correct) pairs.

Exposes the interface used by sampling guidance and offline return labeling:
  - encode_state(history) -> [B, K]
  - predict_correct(state, kc_idx) -> [B]
  - simulate_path(initial_history, path) -> [B, K]  (default: p>=0.5 → outcome, single path)
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class DKT(nn.Module):
    def __init__(
        self,
        num_kcs: int,
        kc_emb_dim: int = 32,
        corr_emb_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.K = num_kcs
        self.kc_emb = nn.Embedding(num_kcs + 1, kc_emb_dim, padding_idx=num_kcs)
        self.corr_emb = nn.Embedding(3, corr_emb_dim, padding_idx=2)
        self.lstm = nn.LSTM(
            input_size=kc_emb_dim + corr_emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, num_kcs)
        self.hidden_dim = hidden_dim

    def _embed(self, kc: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.kc_emb(kc), self.corr_emb(corr)], dim=-1)

    def forward(
        self,
        kc: torch.Tensor,
        corr: torch.Tensor,
    ) -> torch.Tensor:
        """Returns logits over next-KC P(correct), shape [B, T, K]."""
        x = self._embed(kc, corr)
        h, _ = self.lstm(x)
        return self.head(h)


    @torch.no_grad()
    def _run_lstm(
        self, kc: torch.Tensor, corr: torch.Tensor
    ) -> torch.Tensor:
        x = self._embed(kc, corr)
        h, _ = self.lstm(x)
        return h

    @torch.no_grad()
    def encode_state(self, history: torch.Tensor) -> torch.Tensor:
        """history: [B, T, 2] (kc, correct), -1 in either column means PAD.
        Returns [B, K] knowledge state = sigmoid(head at last position)."""
        B, T, _ = history.shape
        kc = history[..., 0].clone()
        corr = history[..., 1].clone()
        pad_mask = (kc < 0)
        kc[pad_mask] = self.K
        corr[pad_mask] = 2
        corr = corr.clamp(min=0, max=2)
        h = self._run_lstm(kc, corr)
        lengths = (~pad_mask).sum(dim=1).clamp(min=1)
        last_idx = (lengths - 1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.hidden_dim)
        last_h = h.gather(1, last_idx).squeeze(1)
        return torch.sigmoid(self.head(last_h))

    @torch.no_grad()
    def predict_correct(self, state: torch.Tensor, kc_idx: torch.Tensor) -> torch.Tensor:
        """state: [B, K], kc_idx: [B] (or [B, N]). Returns [B] or [B, N]."""
        return state.gather(-1, kc_idx)

    @torch.no_grad()
    def transition(
        self, h_prev: torch.Tensor, c_prev: torch.Tensor, kc: torch.Tensor, corr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step LSTM update. kc/corr are [B] long. h,c are [num_layers, B, H].
        Returns (h, c, state_K) where state_K = sigmoid(head(top_h))."""
        x = self._embed(kc.unsqueeze(1), corr.unsqueeze(1))
        out, (h, c) = self.lstm(x, (h_prev, c_prev))
        state = torch.sigmoid(self.head(out.squeeze(1)))
        return h, c, state

    @torch.no_grad()
    def _init_hidden(
        self, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = history.shape
        kc = history[..., 0].clone()
        corr = history[..., 1].clone()
        pad_mask = (kc < 0)
        kc[pad_mask] = self.K
        corr[pad_mask] = 2
        corr = corr.clamp(min=0, max=2)
        x = self._embed(kc, corr)
        out, (h, c) = self.lstm(x)
        lengths = (~pad_mask).sum(dim=1).clamp(min=1)
        last_idx = (lengths - 1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.hidden_dim)
        last_h = out.gather(1, last_idx).squeeze(1)
        state = torch.sigmoid(self.head(last_h))
        return h, c, state

    @torch.no_grad()
    def simulate_path(
        self,
        initial_history: torch.Tensor,
        path: torch.Tensor,
    ) -> torch.Tensor:
        """Walk ``path`` under the DKT: each step uses predicted P(correct); outcome is
        deterministic ``1`` if ``p >= 0.5`` else ``0``. Returns final state ``[B, K]``."""
        _, L = path.shape
        h, c, state = self._init_hidden(initial_history)
        for t in range(L):
            kc = path[:, t]
            p = state.gather(-1, kc.unsqueeze(-1)).squeeze(-1)
            outcome = (p >= 0.5).long()
            h, c, state = self.transition(h, c, kc, outcome)
        return state

    @torch.no_grad()
    def simulate_path_states(
        self,
        initial_history: torch.Tensor,
        path: torch.Tensor,
    ) -> torch.Tensor:
        """Same as ``simulate_path`` but returns all states along the path ``[B, L+1, K]``."""
        _, L = path.shape
        h, c, state = self._init_hidden(initial_history)
        states = [state]
        for t in range(L):
            kc = path[:, t]
            p = state.gather(-1, kc.unsqueeze(-1)).squeeze(-1)
            outcome = (p >= 0.5).long()
            h, c, state = self.transition(h, c, kc, outcome)
            states.append(state)
        return torch.stack(states, dim=1)
