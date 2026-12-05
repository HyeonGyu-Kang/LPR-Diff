"""K-parametrized tokenizer for LPR learning-path infilling.

A single training example is serialized into a fixed-length token sequence:

    [BOS] LOG(L_LOG) [SEP1] INTER(L_INTER) [SEP2] TGT(L_TGT) [EOS]

Token-id ranges (disjoint), with K = number of KCs / concepts:
    LOG    : kc*2 + correct        in [0,   2K)   (pairs, correctness carried)
    INTER  : 2K + kc               in [2K,  3K)   (concept-only; diffusion target)
    TGT    : 3K + kc               in [3K,  4K)   (concept-only; goal)
    special: BOS/EOS/SEP1/SEP2/PAD/MASK in [4K, 4K+6)

vocab_size = 4K + 6.  K is supplied from the dataset's meta.json.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LPRTokenizer:
    K: int
    L_LOG: int = 60
    L_INTER: int = 20
    L_TGT: int = 20

    def __post_init__(self):
        K = self.K
        self.LOG_OFFSET = 0
        self.INTER_OFFSET = 2 * K
        self.TGT_OFFSET = 3 * K
        base = 4 * K
        self.BOS = base + 0
        self.EOS = base + 1
        self.SEP1 = base + 2
        self.SEP2 = base + 3
        self.PAD = base + 4
        self.MASK = base + 5
        self.vocab_size = 4 * K + 6
        self.mask_token_id = self.MASK
        self.pad_token_id = self.PAD

        self.seq_len = 1 + self.L_LOG + 1 + self.L_INTER + 1 + self.L_TGT + 1
        self.bos_pos = 0
        self.log_start = 1
        self.log_end = 1 + self.L_LOG
        self.sep1_pos = self.log_end
        self.inter_start = self.sep1_pos + 1
        self.inter_end = self.inter_start + self.L_INTER
        self.sep2_pos = self.inter_end
        self.tgt_start = self.sep2_pos + 1
        self.tgt_end = self.tgt_start + self.L_TGT
        self.eos_pos = self.seq_len - 1
        assert self.eos_pos == self.tgt_end, (self.eos_pos, self.tgt_end)

    def enc_log(self, kc: int, corr: int) -> int:
        if kc < 0:
            return self.PAD
        return self.LOG_OFFSET + kc * 2 + int(corr > 0)

    def enc_inter(self, kc: int) -> int:
        if kc < 0:
            return self.PAD
        return self.INTER_OFFSET + kc

    def enc_tgt(self, kc: int) -> int:
        if kc < 0:
            return self.PAD
        return self.TGT_OFFSET + kc

    def dec_inter(self, tok: int) -> int | None:
        if self.INTER_OFFSET <= tok < self.TGT_OFFSET:
            return tok - self.INTER_OFFSET
        return None

    def is_special(self, tok: int) -> bool:
        return tok >= 4 * self.K
