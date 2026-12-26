"""Levy cross-attention for continuous-time series (the E2 pilot layer).

Differences from code/levy_attention.py (the DiT version), each tied to the
repositioning analysis:

  1. p = 1 and the index space IS normalised time: key positions s_i are the
     observation timestamps, GIVEN, not learned.  phi_theta disappears, and with
     it the repulsion/orthogonality losses.  (Analysis section 3.6: the learned
     positioning map was a lossy rank-p hash; on time series the index is real.)

  2. The uncertainty signal is corrected (analysis section 3.1).  Alongside
     U(q) = 1/Lambda_q we compute the value-dispersion term

         tr Sigma_V(q) = sum_l p_l ||V_l||^2 - ||a_bar(q)||^2 ,   p_l = lambda_l/Lambda_q

     and the predicted output deviation

         sigma_hat(q) = sqrt( tr Sigma_V(q) * E[1/Z | Z>=1] )
                      ~ sqrt( tr Sigma_V(q) / Lambda_q )              (Lambda_q >> 1)

     This is exact for the Poisson construction: conditional on Z=z>=1 the atoms
     are i.i.d. from p_l, so Cov[a|Z=z] = Sigma_V/z; the {Z=0} branch contributes
     zero deviation because the fallback returns a_bar exactly.  We use the
     closed-ish form with E[1/Z | Z>=1] evaluated by a short stable series, so the
     signal stays honest at small Lambda_q too.  Cost: one extra O(L) reduction.

  3. Training defaults to the deterministic mean path a_bar(q) with exact
     gradients (analysis sections 3.3-3.4: the Gumbel relaxation created a
     denominator train/inference mismatch and is unnecessary when the mean is
     free).  `sample_train=True` restores Poisson-sampled training via a
     straight-through estimator, kept as an ablation arm (E6).

  4. K-draw inference: redraw only the O(L) count vector K times to get an
     empirical spread s_hat(q) -- the cheap error-bar mode (vs. K full passes
     for MC-dropout / K models for an ensemble).

Shapes: queries are (B, m) target times in [0,1]; keys/values are per-head
projections of n observation tokens with times t_obs (B, n).  Multi-head is
vectorised exactly like the DiT module (heads folded into batch).
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_z_given_pos(lam: torch.Tensor, terms: int = 30) -> torch.Tensor:
    """E[1/Z | Z >= 1] for Z ~ Poisson(lam), elementwise.

    E[1/Z | Z>=1] = (sum_{z>=1} lam^z/(z z!)) * e^-lam / (1 - e^-lam).
    The series converges fast for the lam ranges seen in practice (< ~50);
    for large lam we use the 1/lam asymptote, which is accurate to <2% by lam=20.
    """
    lam = lam.clamp_min(1e-6)
    small = lam < 20.0
    ls = lam.clamp(max=20.0)
    z = torch.arange(1, terms + 1, device=lam.device, dtype=lam.dtype)
    # sum_z ls^z / (z * z!) computed in log space for stability
    log_t = z * torch.log(ls.unsqueeze(-1)) - torch.lgamma(z + 1) - torch.log(z)
    s = torch.exp(log_t).sum(-1)
    exact = s * torch.exp(-ls) / (1.0 - torch.exp(-ls)).clamp_min(1e-12)
    return torch.where(small, exact, 1.0 / lam)


class LevyTimeAttention(nn.Module):
    """Multi-head Levy cross-attention over a 1D (time) index space.

    forward(q_feat, q_time, k_feat, k_time, v_feat) -> (out, sig)
      q_feat (B,m,dim)   query features (time embeddings + variable embeddings)
      q_time (B,m)       query times in [0,1]        -- used only for masking/diagnostics
      k_feat (B,n,dim)   observation-token features
      k_time (B,n)       observation times in [0,1]  -- these ARE the positions s_i
      v_feat (B,n,dim)   value features (default: = k_feat)
      key_mask (B,n)     True where the token is a real observation

    sig is a dict of per-query signals, all (B,m), all pre-sample:
      'Lambda'   total intensity  tau * sum_i kappa(q,k_i)     (evidence)
      'U'        1/Lambda                                       (paper's old signal)
      'trSigmaV' value dispersion under the sampling density    (disagreement)
      'sigma'    predicted output deviation  sqrt(trSigmaV * E[1/Z|Z>=1])  <- OURS
    Head aggregation: mean over heads (paper Appendix, Multi-Head Extension).
    """

    def __init__(self, dim: int, num_heads: int = 4, eps: float = 0.125,
                 tau: float = 0.5, sample_train: bool = False, qkv_bias: bool = True,
                 chan_axis: bool = False, eps_v: float = 0.125):
        """chan_axis=True adds a SECOND, learned index axis (analysis follow-up to
        the flat-eps-ladder finding): s_i = (t_i, sigmoid(w_v . k_i)).  Time stays
        given; only the non-physical channel coordinate is learned.  Without it,
        all variables observed near the same time collide in the same value bin."""
        super().__init__()
        assert dim % num_heads == 0
        self.h, self.dh = num_heads, dim // num_heads
        self.eps, self.tau = eps, tau
        self.chan_axis, self.eps_v = chan_axis, eps_v
        self.Lt = math.ceil(1.0 / eps)         # time-axis bins
        self.Lv = math.ceil(1.0 / eps_v) if chan_axis else 1
        self.L = self.Lt * self.Lv
        self.delta = (1.0 / self.Lt) * ((1.0 / self.Lv) if chan_axis else 1.0)
        self.xi = math.sqrt(self.dh)
        self.sample_train = sample_train
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)
        if chan_axis:
            self.w_v = nn.Linear(dim, num_heads)   # per-head learned channel coord
        gt = (torch.arange(self.Lt).float() + 0.5) / self.Lt
        self.register_buffer("grid", gt, persistent=False)     # (Lt,) time centres
        if chan_axis:
            gv = (torch.arange(self.Lv).float() + 0.5) / self.Lv
            self.register_buffer("grid_v", gv, persistent=False)
        self.mode = "mean"      # eval: 'mean' | 'poisson'
        self.last_sig = None

    # ---- pieces ---------------------------------------------------------
    def _fold(self, x: torch.Tensor) -> torch.Tensor:
        B, n, _ = x.shape
        return x.reshape(B, n, self.h, self.dh).permute(0, 2, 1, 3).reshape(B * self.h, n, self.dh)

    def _key_bin_gauss(self, k_feat: torch.Tensor, t_obs: torch.Tensor,
                       key_mask: torch.Tensor | None) -> torch.Tensor:
        """Unnormalised (separable) Gaussian weight of every key on every bin,
        per head: (BH, n, L).  1D: bins are time cells.  With chan_axis, bins are
        (time x learned-channel) cells and the weight is a product Gaussian."""
        B, n = t_obs.shape
        dt = self.grid.view(1, 1, -1) - t_obs.unsqueeze(-1)            # (B,n,Lt)
        gt = torch.exp(-0.5 * (dt / self.eps) ** 2)
        if self.chan_axis:
            cv = torch.sigmoid(self.w_v(k_feat))                       # (B,n,h)
            dv = self.grid_v.view(1, 1, 1, -1) - cv.unsqueeze(-1)      # (B,n,h,Lv)
            gv = torch.exp(-0.5 * (dv / self.eps_v) ** 2)
            g = gt.unsqueeze(2).unsqueeze(-1) * gv.unsqueeze(-2)       # (B,n,h,Lt,Lv)
            g = g.permute(0, 2, 1, 3, 4).reshape(B * self.h, n, self.L)
        else:
            g = gt.repeat_interleave(self.h, dim=0)                    # (BH,n,Lt)
        if key_mask is not None:
            g = g * key_mask.repeat_interleave(self.h, 0).unsqueeze(-1).to(g.dtype)
        return g

    def _mollifier_from(self, g: torch.Tensor) -> torch.Tensor:
        """Grid-renormalised mollifier from raw Gaussians; Delta*sum_l = 1 per key."""
        return g / (self.delta * g.sum(-1, keepdim=True) + 1e-12)

    def _field_from(self, g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Partition-of-unity value field V_l, (BH,L,dh), from raw Gaussians."""
        w = g / (g.sum(1, keepdim=True) + 1e-12)
        return torch.bmm(w.transpose(1, 2), v)

    # ---- forward --------------------------------------------------------
    def forward(self, q_feat, q_time, k_feat, k_time, v_feat=None, key_mask=None):
        B, m, _ = q_feat.shape
        n = k_feat.shape[1]
        v_feat = k_feat if v_feat is None else v_feat
        q = self._fold(self.q_proj(q_feat))                            # (BH,m,dh)
        k = self._fold(self.k_proj(k_feat))
        v = self._fold(self.v_proj(v_feat))

        # Stage 2: cosine kernel; masked keys contribute zero intensity
        qn, kn = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        kappa = torch.exp(self.xi * torch.bmm(qn, kn.transpose(1, 2)))  # (BH,m,n)
        if key_mask is not None:
            kappa = kappa * key_mask.repeat_interleave(self.h, 0).unsqueeze(1).to(kappa.dtype)

        g = self._key_bin_gauss(k_feat, k_time, key_mask)               # (BH,n,L)
        moll = self._mollifier_from(g)
        lam = self.tau * self.delta * torch.bmm(kappa, moll)            # (BH,m,L)
        Lam = lam.sum(-1)                                               # (BH,m) = tau*sum kappa
        p_l = lam / (Lam.unsqueeze(-1) + 1e-12)

        V = self._field_from(g, v)                                      # (BH,L,dh)
        a_mean = torch.bmm(p_l, V)                                      # (BH,m,dh)

        # ---- corrected uncertainty signal (analysis 3.1) ----
        e2 = torch.bmm(p_l, (V * V).sum(-1, keepdim=True)).squeeze(-1)  # E||V||^2 under p_l
        tr_sig = (e2 - (a_mean * a_mean).sum(-1)).clamp_min(0.0)        # (BH,m)
        sigma = torch.sqrt(tr_sig * _inv_z_given_pos(Lam) + 1e-12)

        # ---- output path ----
        if self.training and self.sample_train:
            c = torch.poisson(lam.detach().clamp_min(0))
            tot = c.sum(-1, keepdim=True)
            a_samp = torch.bmm(c, V) / (tot + 1e-12)
            fb = (tot < 1.0).to(a_samp.dtype)
            a_hard = (1 - fb) * a_samp + fb * a_mean
            a = a_mean + (a_hard - a_mean).detach()      # straight-through: E[a_hard]=a_mean
        elif (not self.training) and self.mode == "poisson":
            c = torch.poisson(lam.clamp_min(0))
            tot = c.sum(-1, keepdim=True)
            a_samp = torch.bmm(c, V) / (tot + 1e-12)
            fb = (tot < 1.0).to(a_samp.dtype)
            a = (1 - fb) * a_samp + fb * a_mean
        else:
            a = a_mean

        out = a.reshape(B, self.h, m, self.dh).permute(0, 2, 1, 3).reshape(B, m, -1)
        agg = lambda x: x.reshape(B, self.h, m).mean(1)
        self.last_sig = {"Lambda": agg(Lam), "U": agg(1.0 / (Lam + 1e-12)),
                         "trSigmaV": agg(tr_sig), "sigma": agg(sigma)}
        return self.out_proj(out), self.last_sig

    # ---- K-draw error bars ------------------------------------------------
    @torch.no_grad()
    def k_draw_spread(self, q_feat, q_time, k_feat, k_time, v_feat=None,
                      key_mask=None, K: int = 8):
        """Empirical spread of K Poisson redraws of the LAYER output.

        Only the O(L) count vector is redrawn; kernel/field are computed once.
        Returns (a_draws (K,B,m,dim_head*h pre-proj), spread (B,m))."""
        B, m, _ = q_feat.shape
        v_feat = k_feat if v_feat is None else v_feat
        q = self._fold(self.q_proj(q_feat)); k = self._fold(self.k_proj(k_feat))
        v = self._fold(self.v_proj(v_feat))
        qn, kn = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        kappa = torch.exp(self.xi * torch.bmm(qn, kn.transpose(1, 2)))
        if key_mask is not None:
            kappa = kappa * key_mask.repeat_interleave(self.h, 0).unsqueeze(1).to(kappa.dtype)
        g = self._key_bin_gauss(k_feat, k_time, key_mask)
        moll = self._mollifier_from(g)
        lam = self.tau * self.delta * torch.bmm(kappa, moll)
        Lam = lam.sum(-1, keepdim=True)
        V = self._field_from(g, v)
        a_mean = torch.bmm(lam, V) / (Lam + 1e-12)
        draws = []
        for _ in range(K):
            c = torch.poisson(lam.clamp_min(0))
            tot = c.sum(-1, keepdim=True)
            a_s = torch.bmm(c, V) / (tot + 1e-12)
            fb = (tot < 1.0).to(a_s.dtype)
            draws.append((1 - fb) * a_s + fb * a_mean)
        A = torch.stack(draws)                                          # (K,BH,m,dh)
        spread = A.std(0).norm(dim=-1)                                  # (BH,m)
        return A, spread.reshape(B, self.h, m).mean(1)


class SoftmaxTimeAttention(nn.Module):
    """Matched softmax cross-attention control (same projections, cosine logits).

    Exposes the two softmax-side uncertainty controls of the paper's Exp-3:
      'partition' 1 / sum_i kappa(q,k_i)   (same functional as U(q))
      'entropy'   attention-weight entropy
    """

    def __init__(self, dim: int, num_heads: int = 4, qkv_bias: bool = True):
        super().__init__()
        assert dim % num_heads == 0
        self.h, self.dh = num_heads, dim // num_heads
        self.xi = math.sqrt(self.dh)
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)
        self.last_sig = None

    def _fold(self, x):
        B, n, _ = x.shape
        return x.reshape(B, n, self.h, self.dh).permute(0, 2, 1, 3).reshape(B * self.h, n, self.dh)

    def forward(self, q_feat, q_time, k_feat, k_time, v_feat=None, key_mask=None):
        B, m, _ = q_feat.shape
        v_feat = k_feat if v_feat is None else v_feat
        q = self._fold(self.q_proj(q_feat)); k = self._fold(self.k_proj(k_feat))
        v = self._fold(self.v_proj(v_feat))
        qn, kn = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        logits = self.xi * torch.bmm(qn, kn.transpose(1, 2))            # (BH,m,n)
        if key_mask is not None:
            bad = ~key_mask.repeat_interleave(self.h, 0).unsqueeze(1)
            logits = logits.masked_fill(bad, float("-inf"))
        w = torch.nan_to_num(F.softmax(logits, dim=-1))
        part = torch.exp(logits.masked_fill(logits == float("-inf"), -1e30)).sum(-1)
        ent = -(w.clamp_min(1e-12) * w.clamp_min(1e-12).log()).sum(-1)
        a = torch.bmm(w, v)
        # attention-weighted value dispersion: sum_i alpha_i ||v_i||^2 - ||sum_i alpha_i v_i||^2
        vdisp = torch.bmm(w, (v * v).sum(-1, keepdim=True)).squeeze(-1) - (a * a).sum(-1)
        out = a.reshape(B, self.h, m, self.dh).permute(0, 2, 1, 3).reshape(B, m, -1)
        agg = lambda x: x.reshape(B, self.h, m).mean(1)
        self.last_sig = {"partition": agg(1.0 / (part + 1e-12)), "entropy": agg(ent),
                         "vdisp": agg(vdisp.clamp_min(0))}
        return self.out_proj(out), self.last_sig
