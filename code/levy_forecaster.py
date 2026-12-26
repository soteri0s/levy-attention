"""E1 forecaster: our backbone wrapped in the t-PatchGNN benchmark API.

Implements `model.forecasting(tp_to_predict, observed_data, observed_tp,
observed_mask) -> (B, Lp, D)` so that lib.evaluation.compute_all_losses /
evaluation() run UNMODIFIED -- identical splits, normalisation ([0,1] min-max),
and per-variable-then-average metric as every number in the published table.

Architecture = the pilot's (observation tokens -> softmax encoder blocks ->
ONE cross-attention decode layer, levy or softmax) with two adaptations:
  - tokens are built by flattening the benchmark's (B,L,D) grid + mask into
    per-sample padded (time, variable, value) triplets;
  - queries are ALL (tp_to_predict x variable) pairs (the benchmark masks the
    metric afterwards), decoded in chunks to bound the kappa matrix memory.

The uncertainty signals of the decode layer are exposed per predicted point in
`self.last_sig` (B, Lp, D) so E2-style metrics come free from the same runs.
"""
from __future__ import annotations
import math
import sys
import torch
import torch.nn as nn

sys.path.append("..")                      # t-PatchGNN repo root (lib/)
from levy_layer import LevyTimeAttention, SoftmaxTimeAttention   # local copy


class TimeFourier(nn.Module):
    def __init__(self, dim: int, n_freq: int = 32):
        super().__init__()
        self.freq = nn.Parameter(torch.exp(torch.linspace(0, math.log(1000.0), n_freq)),
                                 requires_grad=False)
        self.proj = nn.Linear(2 * n_freq, dim)

    def forward(self, t):
        ang = t.unsqueeze(-1) * self.freq
        return self.proj(torch.cat([torch.sin(ang), torch.cos(ang)], -1))


class EncBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=~pad_mask, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.norm2(x)))


class Forecaster(nn.Module):
    def __init__(self, n_vars: int, dim: int = 128, enc_layers: int = 3, heads: int = 4,
                 dropout: float = 0.1, variant: str = "levy", eps: float = 0.0625,
                 tau: float = 0.5, chan_axis: bool = True, eps_v: float = 0.125,
                 q_chunk: int = 1024, n_tok_max: int = 4096):
        super().__init__()
        self.n_vars, self.variant, self.q_chunk = n_vars, variant, q_chunk
        self.n_tok_max = n_tok_max
        self.tfour = TimeFourier(dim)
        self.var_emb = nn.Embedding(n_vars, dim)
        self.val_in = nn.Linear(1, dim)
        self.blocks = nn.ModuleList(EncBlock(dim, heads, dropout) for _ in range(enc_layers))
        if variant == "levy":
            self.dec = LevyTimeAttention(dim, num_heads=heads, eps=eps, tau=tau,
                                         chan_axis=chan_axis, eps_v=eps_v)
        else:
            self.dec = SoftmaxTimeAttention(dim, num_heads=heads)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(dim, 1))
        self.last_sig = None

    # ---- benchmark-grid -> token flattening --------------------------------
    def _tokens(self, od, otp, om):
        """(B,L,D) grid + mask -> padded per-sample token lists.
        Returns t (B,n), var (B,n), val (B,n), tok_mask (B,n) bool."""
        B, L, D = od.shape
        flat = om.reshape(B, L * D).bool()
        n = int(flat.sum(1).max().clamp(min=1).item())
        n = min(n, self.n_tok_max)
        # stable sort brings observed entries first, preserving (time, var) order
        idx = torch.argsort(flat.float(), dim=1, descending=True, stable=True)[:, :n]
        tok_mask = torch.gather(flat, 1, idx).clone()
        l_idx, d_idx = idx // D, idx % D
        t = torch.gather(otp, 1, l_idx).clone()
        val = torch.gather(od.reshape(B, L * D), 1, idx).clone()
        # Samples with ZERO observations (USHCN month-chunks have them): an
        # all-masked nn.MultiheadAttention returns NaN, so give such rows one
        # neutral dummy token at t=0, val=0.  Predictions for those rows come
        # from the dummy alone -- a legitimate "no information" response.
        empty = ~tok_mask.any(dim=1)
        if empty.any():
            tok_mask[empty, 0] = True
            t[empty, 0] = 0.0
            val[empty, 0] = 0.0
            d_idx = d_idx.clone()
            d_idx[empty, 0] = 0
        return t, d_idx, val, tok_mask

    # ---- benchmark API -----------------------------------------------------
    def forecasting(self, tp_to_predict, observed_data, observed_tp, observed_mask):
        B, Lp = tp_to_predict.shape
        D = self.n_vars
        t, d, val, tmask = self._tokens(observed_data, observed_tp, observed_mask)
        x = self.val_in(val.unsqueeze(-1)) + self.tfour(t) + self.var_emb(d)
        for blk in self.blocks:
            x = blk(x, tmask)

        qt = tp_to_predict.unsqueeze(-1).expand(B, Lp, D).reshape(B, Lp * D)
        qd = torch.arange(D, device=qt.device).view(1, 1, D).expand(B, Lp, D).reshape(B, -1)
        qf = self.tfour(qt) + self.var_emb(qd)

        outs, sig_acc = [], {}
        for s in range(0, Lp * D, self.q_chunk):
            e = min(s + self.q_chunk, Lp * D)
            out, sig = self.dec(qf[:, s:e], qt[:, s:e], x, t, key_mask=tmask)
            outs.append(out)
            for k, v in sig.items():
                sig_acc.setdefault(k, []).append(v)
        out = torch.cat(outs, dim=1)
        pred = self.head(out).squeeze(-1).reshape(B, Lp, D)
        self.last_sig = {k: torch.cat(v, dim=1).reshape(B, Lp, D) for k, v in sig_acc.items()}
        return pred
