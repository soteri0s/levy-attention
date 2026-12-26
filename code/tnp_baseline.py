"""Transformer Neural Process (TNP-D) baseline: a model that is probabilistic
*by construction*, for the objection "why not just use a model that already
emits per-query predictive variance?".

TNP-D (Nguyen & Grover, ICML 2022) conditions on a context set and emits a
Gaussian per target point through one masked transformer over
[context tokens ; target tokens]. Trained by maximum likelihood, so the
predictive sigma is native rather than read off a frozen model.

Matched to our protocol on purpose: same InterpolationDataset, same splits,
same masking, same (time, variable) tokenisation, same d_model/depth/heads
budget as PilotModel, same optimiser and epoch count. The only difference is
the estimator being compared.

Scored on ITS OWN error stream (it predicts differently by construction),
exactly like the deep ensemble and the Gaussian-NLL head elsewhere.
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn

from model import TimeFourier


class TNPBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask, pad_mask):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask,
                         key_padding_mask=pad_mask, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.norm2(x)))


class TNPD(nn.Module):
    """Deterministic TNP. Context tokens carry their value; target tokens do not.
    Causal-style mask: targets attend to context and to themselves only, so no
    target ever sees another target's answer."""

    def __init__(self, n_vars, d_model=128, enc_layers=3, heads=4, dropout=0.1,
                 min_sigma=1e-3, **_):
        super().__init__()
        self.d = d_model
        self.tfour = TimeFourier(d_model)
        self.var_emb = nn.Embedding(n_vars, d_model)
        self.val_proj = nn.Linear(1, d_model)
        self.ctx_flag = nn.Parameter(torch.zeros(d_model))
        self.tgt_flag = nn.Parameter(torch.zeros(d_model))
        self.blocks = nn.ModuleList(
            [TNPBlock(d_model, heads, dropout) for _ in range(enc_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, 2))
        self.min_sigma = min_sigma

    def _tokens(self, batch):
        ct = (self.tfour(batch["obs_time"]) + self.var_emb(batch["obs_var"])
              + self.val_proj(batch["obs_val"].unsqueeze(-1)) + self.ctx_flag)
        tt = (self.tfour(batch["q_time"]) + self.var_emb(batch["q_var"])
              + self.tgt_flag)
        return ct, tt

    def forward(self, batch):
        ct, tt = self._tokens(batch)
        B, nc, _ = ct.shape
        nt = tt.shape[1]
        x = torch.cat([ct, tt], 1)
        pad = torch.cat([~batch["obs_mask"], ~batch["q_mask"]], 1)          # True = ignore
        n = nc + nt
        m = torch.zeros(n, n, dtype=torch.bool, device=x.device)
        m[:, nc:] = True                                                     # nobody attends to targets
        idx = torch.arange(nt, device=x.device)
        m[nc + idx, nc + idx] = False                                        # except itself
        for blk in self.blocks:
            x = blk(x, m, pad)
        out = self.head(self.norm(x[:, nc:]))
        mu = out[..., 0]
        sigma = torch.nn.functional.softplus(out[..., 1]) + self.min_sigma
        return mu, sigma

    def loss(self, batch):
        mu, sigma = self(batch)
        m = batch["q_mask"]
        y = batch["q_val"]
        nll = 0.5 * (math.log(2 * math.pi) + 2 * torch.log(sigma)
                     + ((y - mu) / sigma) ** 2)
        return (nll * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def tnp_err_and_sigma(model, dl, device):
    """-> (|error|, predictive sigma) over all held-out queries, its own stream."""
    model.eval()
    errs, sigs = [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, sigma = model(batch)
        m = batch["q_mask"]
        errs.append((mu - batch["q_val"]).abs()[m].cpu().numpy())
        sigs.append(sigma[m].cpu().numpy())
    return np.concatenate(errs), np.concatenate(sigs)


@torch.no_grad()
def tnp_crps(model, dl, device):
    """Closed-form Gaussian CRPS, comparable to our tab:crps rows."""
    from math import sqrt, pi
    model.eval()
    tot, cnt = 0.0, 0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, sigma = model(batch)
        m = batch["q_mask"]
        z = ((batch["q_val"] - mu) / sigma)
        nd = torch.distributions.Normal(0., 1.)
        crps = sigma * (z * (2 * nd.cdf(z) - 1) + 2 * torch.exp(nd.log_prob(z))
                        - 1.0 / sqrt(pi))
        tot += float((crps * m).sum()); cnt += int(m.sum())
    return tot / max(cnt, 1)
