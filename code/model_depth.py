"""model_depth -- the backbone with the operator in several layers (DECLARED_REV3_DEPTH).

DepthModel(PilotModel) keeps PilotModel's construction order and replaces, per
encoder block, the self-attention by one of
    "dot"  : nn.MultiheadAttention, the paper's encoder block (unchanged class)
    "levy" : LevyTimeAttention as self-attention (q = k = v = the block input,
             positions = observation timestamps, learned channel axis), mean path
    "cos"  : the cosine-softmax control (SoftmaxTimeAttentionX) as self-attention
and the decode layer by "levy" or "cos".

Arms of the protocol
    A0 = dot,dot,dot + levy   (the paper's model; identical to PilotModel, T4)
    A1 = levy x3    + levy    (Levy throughout)
    A2 = dot,dot,levy + levy  (two Levy layers)
    C1 = cos x3     + cos     (matched control of A1)
    K5 = A0 with grid eps = (1/32, 1/16)

Every time-attention encoder block stores, after its forward, the per-token
signals of its layer (head means, (B,n)): Lambda, trSigmaV, sigma for Levy;
vdisp, partition for the cosine control; plus Lambda_noself = Lambda minus the
query's own key term tau*kappa(q_i,k_i) (head-averaged). It also keeps its
inputs (last_in, last_t, last_mask) so the thinning identity can be evaluated
with the keys frozen.

The decode layer's normalised per-token intensity mass is exposed by
token_weights(): for the Levy layer the mass token i contributes to lambda_q is
tau*kappa(q,k_i) (the mollifier integrates to one), so p_i = kappa_i / sum_j
kappa_j per head; for the cosine control it is the softmax weight alpha_i.
Both are returned as (B,m,n) head means and are used to carry encoder-layer
signals to the query: Lambda_bar^(l)_q = sum_i p_i Lambda^(l)_i.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import PilotModel, EncBlock
from levy_layer import LevyTimeAttention, SoftmaxTimeAttention
import rev1_lib as L

ARMS = {
    "A0": (("dot", "dot", "dot"), "levy"),
    "A1": (("levy", "levy", "levy"), "levy"),
    "A2": (("dot", "dot", "levy"), "levy"),
    "C1": (("cos", "cos", "cos"), "cos"),
    "K5": (("dot", "dot", "dot"), "levy"),
}
K5_GRID = dict(eps=1.0 / 32, eps_v=1.0 / 16)


class TimeAttnBlock(nn.Module):
    """EncBlock whose self-attention is a time-attention layer (levy or cos)."""

    def __init__(self, dim: int, heads: int, dropout: float, kind: str,
                 eps: float, eps_v: float, tau: float):
        super().__init__()
        assert kind in ("levy", "cos")
        self.kind = kind
        self.norm1 = nn.LayerNorm(dim)
        if kind == "levy":
            self.attn = LevyTimeAttention(dim, num_heads=heads, eps=eps, tau=tau,
                                          chan_axis=True, eps_v=eps_v)
        else:
            self.attn = L.SoftmaxTimeAttentionX(dim, num_heads=heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)
        self.last_sig = None
        self.last_in = self.last_t = self.last_mask = None

    def self_term(self, h: torch.Tensor) -> torch.Tensor:
        """kappa(q_i, k_i) per token, head mean, (B,n): the query's own key term.
        q and k use different projections, so this is not the constant e^{sqrt d}."""
        a = self.attn
        q = a._fold(a.q_proj(h)); k = a._fold(a.k_proj(h))
        qn, kn = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        diag = torch.exp(a.xi * (qn * kn).sum(-1))                    # (BH,n)
        B = h.shape[0]
        return diag.reshape(B, a.h, -1).mean(1)

    def forward(self, x, pad_mask, t_obs):
        h = self.norm1(x)
        a, sig = self.attn(h, t_obs, h, t_obs, key_mask=pad_mask)
        self.last_in, self.last_t, self.last_mask = h.detach(), t_obs, pad_mask
        with torch.no_grad():
            diag = self.self_term(h)
            sig = dict(sig)
            if self.kind == "levy":
                sig["Lambda_noself"] = (sig["Lambda"] - self.attn.tau * diag).clamp_min(1e-12)
            else:
                Z = 1.0 / (sig["partition"] + 1e-12)
                sig["Lambda"] = Z
                sig["Lambda_noself"] = (Z - diag).clamp_min(1e-12)
        self.last_sig = {k: v.detach() for k, v in sig.items()}
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.norm2(x)))


class DepthModel(PilotModel):
    def __init__(self, n_vars: int, enc_kinds=("dot", "dot", "dot"), dec_kind="levy",
                 dim=128, enc_layers=3, heads=4, dropout=0.1, eps=0.0625, tau=0.5,
                 eps_v=0.125, chan_axis=True, **kw):
        assert len(enc_kinds) == enc_layers
        variant = "levy" if dec_kind == "levy" else "softmax"
        super().__init__(n_vars, dim=dim, enc_layers=enc_layers, heads=heads, dropout=dropout,
                         variant=variant, eps=eps, tau=tau, eps_v=eps_v, chan_axis=chan_axis, **kw)
        self.enc_kinds, self.dec_kind = tuple(enc_kinds), dec_kind
        if dec_kind == "cos":
            L.install_control(self, "softmax")          # SoftmaxTimeAttentionX decode
        blocks = []
        for i, kind in enumerate(enc_kinds):
            if kind == "dot":
                blocks.append(self.blocks[i])            # the original EncBlock, untouched
            else:
                blocks.append(TimeAttnBlock(dim, heads, dropout, kind, eps, eps_v, tau))
        self.blocks = nn.ModuleList(blocks)

    # --- encoder with per-block inputs ---------------------------------------
    def encode(self, batch):
        x = (self.val_in(batch["obs_val"].unsqueeze(-1))
             + self.tfour(batch["obs_time"]) + self.var_emb(batch["obs_var"]))
        for blk in self.blocks:
            if isinstance(blk, TimeAttnBlock):
                x = blk(x, batch["obs_mask"], batch["obs_time"])
            else:
                x = blk(x, batch["obs_mask"])
        return x

    def time_blocks(self):
        return [(i, b) for i, b in enumerate(self.blocks) if isinstance(b, TimeAttnBlock)]

    # --- decode-layer token weights ------------------------------------------
    @torch.no_grad()
    def token_weights(self, qf, enc, key_mask):
        """(B,m,n) head-mean normalised per-token mass of the decode layer."""
        dec = self.dec
        B, m, _ = qf.shape
        q = dec._fold(dec.q_proj(qf)); k = dec._fold(dec.k_proj(enc))
        logits = dec.xi * torch.bmm(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(1, 2))
        bad = ~key_mask.repeat_interleave(dec.h, 0).unsqueeze(1)
        w = torch.nan_to_num(F.softmax(logits.masked_fill(bad, float("-inf")), dim=-1))
        return w.reshape(B, dec.h, m, -1).mean(1)


def build_arm(arm: str, n_vars: int, cfg: dict) -> DepthModel:
    enc_kinds, dec_kind = ARMS[arm]
    c = {k: v for k, v in cfg.items() if k != "variant"}
    if arm == "K5":
        c.update(K5_GRID)
    return DepthModel(n_vars, enc_kinds=enc_kinds, dec_kind=dec_kind, **c)


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
