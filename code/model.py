"""Pilot backbone: a small continuous-time interpolation transformer.

Architecture (mTAN-flavoured, deliberately simple):
  - observation tokens:  embed(value) + time-Fourier + variable embedding
  - `enc_layers` softmax self-attention blocks over observation tokens
  - ONE cross-attention decode layer from (time, variable) queries into the
    encoded observations -- this is the layer under study:
        variant='levy'    -> LevyTimeAttention  (positions = timestamps)
        variant='softmax' -> SoftmaxTimeAttention (matched control)
  - MLP head -> scalar prediction per query
    (optional Gaussian-NLL head: predicts log-variance too, a Level-1 baseline)

Dropout lives in the encoder blocks and head so the SAME trained model gives
MC-dropout uncertainty at eval by enabling train-mode dropout only.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from levy_layer import LevyTimeAttention, SoftmaxTimeAttention


class TimeFourier(nn.Module):
    def __init__(self, dim: int, n_freq: int = 32):
        super().__init__()
        self.freq = nn.Parameter(torch.exp(torch.linspace(0, math.log(1000.0), n_freq)),
                                 requires_grad=False)
        self.proj = nn.Linear(2 * n_freq, dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:      # (B,n) -> (B,n,dim)
        ang = t.unsqueeze(-1) * self.freq
        return self.proj(torch.cat([torch.sin(ang), torch.cos(ang)], -1))


class EncBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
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


class PilotModel(nn.Module):
    """head_mode:
      'point'      scalar prediction (default)
      'nll'        heteroscedastic Gaussian head (mu, logvar); signal = sigma
      'quantile'   (q10, q50, q90) pinball head; signal = q90 - q10
      'evidential' Deep Evidential Regression NIG head (gamma, nu, alpha, beta);
                   signal = predictive std sqrt(beta(1+nu)/(nu*(alpha-1)))
    nll_head=True kept as alias of head_mode='nll' for backward compat."""

    HEAD_OUT = {"point": 1, "nll": 2, "quantile": 3, "evidential": 4}

    def __init__(self, n_vars: int, dim: int = 128, enc_layers: int = 3,
                 heads: int = 4, dropout: float = 0.1, variant: str = "levy",
                 eps: float = 0.125, tau: float = 0.5, nll_head: bool = False,
                 sample_train: bool = False, chan_axis: bool = False,
                 eps_v: float = 0.125, head_mode: str = "point"):
        super().__init__()
        if nll_head:
            head_mode = "nll"
        assert head_mode in self.HEAD_OUT
        self.variant, self.head_mode = variant, head_mode
        self.nll_head = head_mode == "nll"
        self.tfour = TimeFourier(dim)
        self.var_emb = nn.Embedding(n_vars, dim)
        self.val_in = nn.Linear(1, dim)
        self.blocks = nn.ModuleList(EncBlock(dim, heads, dropout) for _ in range(enc_layers))
        if variant == "levy":
            self.dec = LevyTimeAttention(dim, num_heads=heads, eps=eps, tau=tau,
                                         sample_train=sample_train,
                                         chan_axis=chan_axis, eps_v=eps_v)
        else:
            self.dec = SoftmaxTimeAttention(dim, num_heads=heads)
        self.pre_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                      nn.Dropout(dropout))
        self.out_head = nn.Linear(dim, self.HEAD_OUT[head_mode])
        self.last_features = None      # penultimate features (for DDU-style density)

    def encode(self, batch):
        x = (self.val_in(batch["obs_val"].unsqueeze(-1))
             + self.tfour(batch["obs_time"]) + self.var_emb(batch["obs_var"]))
        for blk in self.blocks:
            x = blk(x, batch["obs_mask"])
        return x

    def forward(self, batch):
        enc = self.encode(batch)
        qf = self.tfour(batch["q_time"]) + self.var_emb(batch["q_var"])
        out, sig = self.dec(qf, batch["q_time"], enc, batch["obs_time"],
                            key_mask=batch["obs_mask"])
        feat = self.pre_head(out)
        self.last_features = feat
        h = self.out_head(feat)
        if self.head_mode == "nll":
            mu, logv = h[..., 0], h[..., 1].clamp(-8, 6)
            return mu, logv, sig
        if self.head_mode == "quantile":
            return h[..., 1], h, sig                 # median as point pred
        if self.head_mode == "evidential":
            gamma = h[..., 0]
            return gamma, h, sig
        return h[..., 0], None, sig

    def loss(self, batch, der_lambda: float = 0.01):
        mu, aux, _ = self(batch)
        m = batch["q_mask"]
        y = batch["q_val"]
        if self.head_mode == "nll":
            logv = aux
            nll = 0.5 * (logv + (mu - y) ** 2 / logv.exp())
            return (nll * m).sum() / m.sum()
        if self.head_mode == "quantile":
            qs = (0.1, 0.5, 0.9)
            l = 0.0
            for i, q in enumerate(qs):
                d = y - aux[..., i]
                l = l + torch.maximum(q * d, (q - 1) * d)
            return (l * m).sum() / m.sum()
        if self.head_mode == "evidential":
            # Deep Evidential Regression (Amini et al. 2020), NIG NLL + evidence reg.
            gamma = aux[..., 0]
            nu = F.softplus(aux[..., 1]) + 1e-4
            alpha = F.softplus(aux[..., 2]) + 1.0 + 1e-4
            beta = F.softplus(aux[..., 3]) + 1e-4
            om = 2.0 * beta * (1.0 + nu)
            nll = (0.5 * torch.log(math.pi / nu) - alpha * torch.log(om)
                   + (alpha + 0.5) * torch.log(nu * (y - gamma) ** 2 + om)
                   + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
            reg = (y - gamma).abs() * (2.0 * nu + alpha)
            l = nll + der_lambda * reg
            return (l * m).sum() / m.sum()
        return (((mu - y) ** 2) * m).sum() / m.sum()

    @torch.no_grad()
    def head_uncertainty(self, batch):
        """Per-query uncertainty from the trained head (post-decode signal)."""
        mu, aux, _ = self(batch)
        if self.head_mode == "nll":
            return torch.exp(0.5 * aux)
        if self.head_mode == "quantile":
            return aux[..., 2] - aux[..., 0]
        if self.head_mode == "evidential":
            nu = F.softplus(aux[..., 1]) + 1e-4
            alpha = F.softplus(aux[..., 2]) + 1.0 + 1e-4
            beta = F.softplus(aux[..., 3]) + 1e-4
            return torch.sqrt(beta * (1.0 + nu) / (nu * alpha))
        raise ValueError("point head has no head uncertainty")
