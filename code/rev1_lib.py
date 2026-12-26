"""rev1_lib -- shared pieces for the TMLR revision-1 re-evaluation (DECLARED_REV1).

Contents
  * DotSoftmaxTimeAttention   : standard dot-product softmax control (R7)
  * SoftmaxTimeAttentionX     : the paper's cosine-softmax control, plus two
                                read-outs: Kish ESS and the transplanted
                                sqrt(dispersion / partition) (R3)
  * levy_projected(...)       : per-head Sigma_V projected through the head's
                                local linearisation -> D_g and sigma_g (R5)
  * thinning_check(...)       : E[Lambda^pi] = pi * Lambda (R6)
  * calibration / CRPS / coverage / conformal (A/B split, parameter-free,
    legacy double-use) / interval score  (R1, R2)
  * decomposition scale  s^2 = a D + b U + c  (R5)
  * dilution ingredients (R4)

Everything here is deterministic given its inputs; the only RNG use is the
thinning draws and the A/B record split, both seeded explicitly.
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm
from scipy.optimize import minimize

from levy_layer import LevyTimeAttention, SoftmaxTimeAttention, _inv_z_given_pos

SQRT_PI = float(np.sqrt(np.pi))
ALPHAS = (0.2, 0.1, 0.05)


# ============================================================================
# 1. Controls and read-outs
# ============================================================================
def _softmax_readouts(logits: torch.Tensor, v: torch.Tensor, B: int, h: int, m: int):
    """Shared read-outs of a softmax layer from its (BH,m,n) logits (-inf on pads)."""
    w = torch.nan_to_num(F.softmax(logits, dim=-1))
    part = torch.exp(logits.masked_fill(logits == float("-inf"), -1e30)).sum(-1)
    ent = -(w.clamp_min(1e-12) * w.clamp_min(1e-12).log()).sum(-1)
    a = torch.bmm(w, v)
    vdisp = (torch.bmm(w, (v * v).sum(-1, keepdim=True)).squeeze(-1) - (a * a).sum(-1)).clamp_min(0)
    kish_inv = (w * w).sum(-1)                       # 1 / ESS_Kish  (higher = fewer effective keys)
    agg = lambda x: x.reshape(B, h, m).mean(1)
    sig = {"partition": agg(1.0 / (part + 1e-12)),   # 1/Z, the paper's control signal
           "entropy": agg(ent),
           "vdisp": agg(vdisp),
           "kish": agg(kish_inv),
           # the transplanted Levy read-out: sqrt(dispersion / partition mass)
           "sqrtDZ": agg(torch.sqrt(vdisp / (part + 1e-12) + 1e-12)),
           # the Kish-normalised standard error: sqrt(dispersion * sum w^2)
           "sqrtDkish": agg(torch.sqrt(vdisp * kish_inv + 1e-12))}
    return a, sig


class SoftmaxTimeAttentionX(SoftmaxTimeAttention):
    """The paper's matched control (cosine logits), with the extra read-outs."""

    def forward(self, q_feat, q_time, k_feat, k_time, v_feat=None, key_mask=None):
        B, m, _ = q_feat.shape
        v_feat = k_feat if v_feat is None else v_feat
        q = self._fold(self.q_proj(q_feat)); k = self._fold(self.k_proj(k_feat))
        v = self._fold(self.v_proj(v_feat))
        qn, kn = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        logits = self.xi * torch.bmm(qn, kn.transpose(1, 2))
        if key_mask is not None:
            bad = ~key_mask.repeat_interleave(self.h, 0).unsqueeze(1)
            logits = logits.masked_fill(bad, float("-inf"))
        a, sig = _softmax_readouts(logits, v, B, self.h, m)
        out = a.reshape(B, self.h, m, self.dh).permute(0, 2, 1, 3).reshape(B, m, -1)
        self.last_sig = sig
        return self.out_proj(out), sig


class DotSoftmaxTimeAttention(SoftmaxTimeAttention):
    """Standard attention: unnormalised dot-product logits q.k / sqrt(d_h)."""

    def forward(self, q_feat, q_time, k_feat, k_time, v_feat=None, key_mask=None):
        B, m, _ = q_feat.shape
        v_feat = k_feat if v_feat is None else v_feat
        q = self._fold(self.q_proj(q_feat)); k = self._fold(self.k_proj(k_feat))
        v = self._fold(self.v_proj(v_feat))
        logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.dh)
        if key_mask is not None:
            bad = ~key_mask.repeat_interleave(self.h, 0).unsqueeze(1)
            logits = logits.masked_fill(bad, float("-inf"))
        a, sig = _softmax_readouts(logits, v, B, self.h, m)
        out = a.reshape(B, self.h, m, self.dh).permute(0, 2, 1, 3).reshape(B, m, -1)
        self.last_sig = sig
        return self.out_proj(out), sig


def install_control(model, kind: str):
    """Replace model.dec (built as the paper's softmax control) by the requested
    control layer. Called right after construction, before training."""
    dim, heads = model.dec.q_proj.in_features, model.dec.h
    if kind == "softmax":
        model.dec = SoftmaxTimeAttentionX(dim, num_heads=heads)
    elif kind == "dotsoftmax":
        model.dec = DotSoftmaxTimeAttention(dim, num_heads=heads)
    else:
        raise ValueError(kind)
    return model


# ============================================================================
# 2. Levy internals: per-head quantities and the head-projected disagreement
# ============================================================================
def levy_perhead(dec: LevyTimeAttention, qf, k_feat, k_time, key_mask):
    """Mirror of LevyTimeAttention.forward (mean path) returning per-head pieces:
    p_l (BH,m,L), V (BH,L,dh), a_mean (BH,m,dh), Lam (BH,m), tr_sig (BH,m)."""
    B, m, _ = qf.shape
    q = dec._fold(dec.q_proj(qf)); k = dec._fold(dec.k_proj(k_feat)); v = dec._fold(dec.v_proj(k_feat))
    qn, kn = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    kappa = torch.exp(dec.xi * torch.bmm(qn, kn.transpose(1, 2)))
    if key_mask is not None:
        kappa = kappa * key_mask.repeat_interleave(dec.h, 0).unsqueeze(1).to(kappa.dtype)
    g = dec._key_bin_gauss(k_feat, k_time, key_mask)
    moll = dec._mollifier_from(g)
    lam = dec.tau * dec.delta * torch.bmm(kappa, moll)
    Lam = lam.sum(-1)
    p_l = lam / (Lam.unsqueeze(-1) + 1e-12)
    V = dec._field_from(g, v)
    a_mean = torch.bmm(p_l, V)
    e2 = torch.bmm(p_l, (V * V).sum(-1, keepdim=True)).squeeze(-1)
    tr_sig = (e2 - (a_mean * a_mean).sum(-1)).clamp_min(0.0)
    return p_l, V, a_mean, Lam, tr_sig


def levy_projected(model, batch):
    """Head-projected disagreement and operator deviation, per query.

    With g = d mu / d a  (the head's local linearisation at the mean-path output
    a_bar, one backward pass through the small head) and, per head h,
        D_g,h   = sum_l p_l (g_h . V_l)^2 - (g_h . a_bar_h)^2 = g_h^T Sigma_V^h g_h,
    returns
        Dg      = sum_h D_g,h                       (units of mu^2)
        sigma_g = sqrt( sum_h D_g,h * phi(Lambda_h) )  (projected sigma-hat)
    plus mu, the head-mean signals, and a consistency copy of tr Sigma_V.
    Heads draw independent Poisson measures, so their contributions add."""
    dec = model.dec
    B, m = batch["q_time"].shape
    with torch.no_grad():
        enc = model.encode(batch)
        qf = model.tfour(batch["q_time"]) + model.var_emb(batch["q_var"])
        p_l, V, a_mean, Lam, tr_sig = levy_perhead(dec, qf, enc, batch["obs_time"], batch["obs_mask"])
    a_cat = a_mean.reshape(B, dec.h, m, dec.dh).permute(0, 2, 1, 3).reshape(B, m, -1)
    a_cat = a_cat.detach().requires_grad_(True)
    with torch.enable_grad():
        out = dec.out_proj(a_cat)
        feat = model.pre_head(out)
        mu = model.out_head(feat)[..., 0]
        (g_cat,) = torch.autograd.grad(mu.sum(), a_cat)
    with torch.no_grad():
        g = g_cat.reshape(B, m, dec.h, dec.dh).permute(0, 2, 1, 3).reshape(B * dec.h, m, dec.dh)
        u = torch.bmm(g, V.transpose(1, 2))                       # (BH,m,L): g_h . V_l
        gm = (g * a_mean).sum(-1)                                 # g_h . a_bar_h
        Dg_h = ((p_l * u * u).sum(-1) - gm * gm).clamp_min(0.0)   # (BH,m)
        phi = _inv_z_given_pos(Lam)
        Dg = Dg_h.reshape(B, dec.h, m).sum(1)
        sig_g = torch.sqrt((Dg_h * phi).reshape(B, dec.h, m).sum(1) + 1e-12)
        trS_mean = tr_sig.reshape(B, dec.h, m).mean(1)
        Lam_mean = Lam.reshape(B, dec.h, m).mean(1)
        Lam_min = Lam.reshape(B, dec.h, m).min(1).values
    return {"mu": mu.detach(), "Dg": Dg, "sigma_g": sig_g, "trS_check": trS_mean,
            "Lambda_check": Lam_mean, "Lambda_minhead": Lam_min}


@torch.no_grad()
def thinning_check(model, dl, device, pis=(0.9, 0.7, 0.5, 0.3), draws=3, seed=0, max_batches=None):
    """R6: keep each observation independently with prob. pi; compare the query's
    evidence Lambda^pi (averaged over `draws` thinnings) with pi * Lambda.
    Also records how tr Sigma_V and sigma-hat move, for the conditional statement."""
    model.eval()
    if hasattr(model.dec, "mode"):
        model.dec.mode = "mean"
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = {str(pi): {"ratio_Lambda": [], "ratio_trS": [], "ratio_sigma_sqrtpi": []} for pi in pis}
    for bi, batch in enumerate(dl):
        if max_batches is not None and bi >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["q_mask"]
        _, _, sig0 = model(batch)
        L0, T0, S0 = sig0["Lambda"][m], sig0["trSigmaV"][m], sig0["sigma"][m]
        for pi in pis:
            accL = torch.zeros_like(L0); accT = torch.zeros_like(T0); accS = torch.zeros_like(S0)
            for _ in range(draws):
                keep = (torch.rand(batch["obs_mask"].shape, generator=gen) < pi).to(device)
                b2 = dict(batch); b2["obs_mask"] = batch["obs_mask"] & keep
                # every record must keep at least one observation
                empty = b2["obs_mask"].sum(1) == 0
                if empty.any():
                    first = batch["obs_mask"].float().argmax(1)
                    b2["obs_mask"][empty, first[empty]] = True
                _, _, s = model(b2)
                accL += s["Lambda"][m]; accT += s["trSigmaV"][m]; accS += s["sigma"][m]
            accL /= draws; accT /= draws; accS /= draws
            o = out[str(pi)]
            o["ratio_Lambda"].append((accL / (pi * L0 + 1e-12)).cpu().numpy())
            o["ratio_trS"].append((accT / (T0 + 1e-12)).cpu().numpy())
            o["ratio_sigma_sqrtpi"].append((accS * math.sqrt(pi) / (S0 + 1e-12)).cpu().numpy())
    res = {}
    for pi, o in out.items():
        r = {k: np.concatenate(v) for k, v in o.items()}
        res[pi] = {"mean_ratio_Lambda": float(r["ratio_Lambda"].mean()),
                   "median_ratio_Lambda": float(np.median(r["ratio_Lambda"])),
                   "q05_ratio_Lambda": float(np.quantile(r["ratio_Lambda"], .05)),
                   "q95_ratio_Lambda": float(np.quantile(r["ratio_Lambda"], .95)),
                   "mean_ratio_trS": float(r["ratio_trS"].mean()),
                   "mean_ratio_sigma_sqrtpi": float(r["ratio_sigma_sqrtpi"].mean()),
                   "n": int(r["ratio_Lambda"].size)}
    return res


# ============================================================================
# 3. Scores, calibration, intervals
# ============================================================================
def gauss_crps(mu, s, y):
    s = np.maximum(s, 1e-6)
    z = (y - mu) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / SQRT_PI)


def robust_standardise(u_cal, u_test):
    """(u - median)/MAD on the calibration split, applied to both. Makes the affine
    scale fit unit-free so every signal, whatever its units, gets the same grid."""
    med = float(np.median(u_cal))
    mad = float(np.median(np.abs(u_cal - med)))
    if not np.isfinite(mad) or mad < 1e-12:
        mad = float(u_cal.std()) if u_cal.std() > 1e-12 else 1.0
    return (u_cal - med) / mad, (u_test - med) / mad


def _affine_scale(a, b, u, floor):
    return np.maximum(a * u + b, floor)


def fit_affine_crps(u_cal, mu_cal, y_cal):
    """s = max(a u + b, floor), (a,b) minimising mean Gaussian CRPS on the
    calibration split: coarse grid then Nelder-Mead. u is already standardised."""
    err = np.abs(y_cal - mu_cal)
    base = float(err.std()) if err.std() > 0 else 1.0
    floor = 1e-3 * base
    best = (0.0, base, np.inf)
    for a in np.linspace(0.0, 4.0, 25) * base:
        for b in np.linspace(0.05, 1.5, 16) * base:
            c = gauss_crps(mu_cal, _affine_scale(a, b, u_cal, floor), y_cal).mean()
            if c < best[2]:
                best = (float(a), float(b), float(c))
    f = lambda p: gauss_crps(mu_cal, _affine_scale(max(p[0], 0.0), p[1], u_cal, floor), y_cal).mean()
    r = minimize(f, x0=np.array(best[:2]), method="Nelder-Mead",
                 options={"xatol": 1e-4 * base, "fatol": 1e-7, "maxiter": 400})
    a, b = (float(max(r.x[0], 0.0)), float(r.x[1])) if r.fun <= best[2] else best[:2]
    return {"a": a, "b": b, "floor": floor}


def apply_affine(fit, u):
    return _affine_scale(fit["a"], fit["b"], u, fit["floor"])


def fit_decomp_crps(D_cal, U_cal, mu_cal, y_cal, D_test, U_test):
    """R5: the predictive scale the decomposition dictates, s^2 = a D + b U + c,
    a,b,c >= 0, fitted by CRPS on the calibration split (D = projected
    disagreement, U = 1/Lambda; both divided by their calibration medians)."""
    dm = max(float(np.median(D_cal)), 1e-12); um = max(float(np.median(U_cal)), 1e-12)
    Dc, Uc, Dt, Ut = D_cal / dm, U_cal / um, D_test / dm, U_test / um
    err = np.abs(y_cal - mu_cal); v = float(err.var()) if err.var() > 0 else 1.0
    def s_of(p, D, U):
        return np.sqrt(np.exp(p[0]) * D + np.exp(p[1]) * U + np.exp(p[2]) + 1e-12)
    f = lambda p: gauss_crps(mu_cal, s_of(p, Dc, Uc), y_cal).mean()
    inits = [np.log([v / 2, v / 2, v / 4]), np.log([v, 1e-3 * v, v / 4]),
             np.log([1e-3 * v, v, v / 4]), np.log([v / 3, v / 3, v / 3])]
    best = None
    for x0 in inits:
        r = minimize(f, x0=x0, method="Nelder-Mead",
                     options={"xatol": 1e-5, "fatol": 1e-8, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    fit = {"a": float(np.exp(p[0])), "b": float(np.exp(p[1])), "c": float(np.exp(p[2])),
           "D_med": dm, "U_med": um, "cal_crps": float(best.fun)}
    return fit, decomp_apply(fit, D_cal, U_cal), decomp_apply(fit, D_test, U_test)


def decomp_apply(fit, D, U):
    return np.sqrt(fit["a"] * D / fit["D_med"] + fit["b"] * U / fit["U_med"] + fit["c"] + 1e-12)


def conformal_q(R_cal, alpha):
    n = len(R_cal)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(R_cal)[min(k, n) - 1])


def interval_score(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def interval_metrics(mu_t, s_t, y_t, mult, alpha):
    lo, hi = mu_t - mult * s_t, mu_t + mult * s_t
    return {"coverage": float(((y_t >= lo) & (y_t <= hi)).mean()),
            "median_width": float(np.median(hi - lo)),
            "mean_width": float((hi - lo).mean()),
            "interval_score": float(interval_score(lo, hi, y_t, alpha).mean())}


def gaussian_block(mu_t, s_t, y_t):
    out = {"crps": float(gauss_crps(mu_t, s_t, y_t).mean())}
    for alpha in ALPHAS:
        z = norm.ppf(1 - alpha / 2)
        out[f"gauss@{int(round((1-alpha)*100))}"] = interval_metrics(mu_t, s_t, y_t, z, alpha)
    return out


def conformal_block(mu_fit, y_fit, u_fit, mu_q, y_q, u_q, mu_t, y_t, u_t, positive):
    """Split conformal with the scale fitted on the FIT half and the quantile on
    the QUANTILE half (record-disjoint). Returns, per alpha, the test coverage
    and width for (i) the split-fitted scale, (ii) the parameter-free scale
    (score |y-mu|/u, nothing fitted; only when u is a positive scale)."""
    uf_s, _ = robust_standardise(u_fit, u_fit)
    _, uq_s = robust_standardise(u_fit, u_q)
    _, ut_s = robust_standardise(u_fit, u_t)
    fit = fit_affine_crps(uf_s, mu_fit, y_fit)
    s_q, s_t = apply_affine(fit, uq_s), apply_affine(fit, ut_s)
    R_q = np.abs(y_q - mu_q) / s_q
    out = {"fit": fit}
    for alpha in ALPHAS:
        key = f"conf@{int(round((1-alpha)*100))}"
        out[key] = interval_metrics(mu_t, s_t, y_t, conformal_q(R_q, alpha), alpha)
        if positive:
            uq_p, ut_p = np.maximum(u_q, 1e-9), np.maximum(u_t, 1e-9)
            out[key + "_paramfree"] = interval_metrics(mu_t, ut_p, y_t,
                                                       conformal_q(np.abs(y_q - mu_q) / uq_p, alpha), alpha)
    return out


def legacy_double_use_block(mu_v, y_v, u_v, mu_t, y_t, u_t):
    """The submitted protocol: scale AND quantile on the full validation set.
    Kept for the appendix, labelled as carrying no guarantee."""
    uv_s, ut_s = robust_standardise(u_v, u_t)
    fit = fit_affine_crps(uv_s, mu_v, y_v)
    s_v, s_t = apply_affine(fit, uv_s), apply_affine(fit, ut_s)
    R_v = np.abs(y_v - mu_v) / s_v
    return {f"conf@{int(round((1-alpha)*100))}": interval_metrics(mu_t, s_t, y_t, conformal_q(R_v, alpha), alpha)
            for alpha in ALPHAS}


def record_split(rec_ids, seed):
    """Deterministic record-level halves of a calibration split. Returns boolean
    masks (A, B) over queries; A and B share no record."""
    recs = np.unique(rec_ids)
    rng = np.random.RandomState(seed + 12345)
    perm = rng.permutation(recs)
    A_recs = set(perm[: len(perm) // 2].tolist())
    A = np.array([r in A_recs for r in rec_ids])
    return A, ~A


# ============================================================================
# 4. Ranking, dilution, reliability
# ============================================================================
def spearman(u, e):
    from scipy.stats import spearmanr
    return float(spearmanr(u, e).correlation)


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def dilution(D, U, err):
    """R4: ingredients of the rank-dilution lemma. x = log D, z = log U = -log Lambda,
    l = log|e|; the combined log-signal is (x+z)/2. Returns the lemma's prediction
    for corr((x+z), l) and the actual values, plus Spearman of D, U, sqrt(DU)."""
    ok = (D > 0) & (U > 0) & (err > 0) & np.isfinite(D) & np.isfinite(U) & np.isfinite(err)
    x, z, l = np.log(D[ok]), np.log(U[ok]), np.log(err[ok])
    sx, sz = float(x.std()), float(z.std())
    rx, rz, rxz = pearson(x, l), pearson(z, l), pearson(x, z)
    denom = math.sqrt(max(sx * sx + sz * sz + 2 * rxz * sx * sz, 1e-24))
    pred = (rx * sx + rz * sz) / denom
    comb = np.sqrt(D[ok] * U[ok])
    return {"s_x": sx, "s_z": sz, "r_x": rx, "r_z": rz, "rho_xz": rxz,
            "pred_corr_combined": pred, "actual_corr_combined": pearson(x + z, l),
            "lemma_predicts_dilution": bool(pred < rx),
            "spearman_D": spearman(D[ok], err[ok]), "spearman_U": spearman(U[ok], err[ok]),
            "spearman_sqrtDU": spearman(comb, err[ok]),
            "observed_dilution": bool(spearman(comb, err[ok]) < spearman(D[ok], err[ok])),
            "n": int(ok.sum())}


def reliability(Dg, U, err, n_bins=10):
    """A1 check: bins of the projected disagreement vs mean squared error, and the
    correlation of the residual (err^2 minus its linear fit on Dg) with U."""
    e2 = err ** 2
    qs = np.quantile(Dg, np.linspace(0, 1, n_bins + 1))
    rows = []
    for i in range(n_bins):
        msk = (Dg >= qs[i]) & (Dg <= qs[i + 1]) if i == n_bins - 1 else (Dg >= qs[i]) & (Dg < qs[i + 1])
        if msk.sum() == 0:
            continue
        rows.append({"bin": i, "mean_Dg": float(Dg[msk].mean()), "mean_err2": float(e2[msk].mean()),
                     "mean_U": float(U[msk].mean()), "n": int(msk.sum())})
    A = np.stack([Dg, np.ones_like(Dg)], 1)
    coef, *_ = np.linalg.lstsq(A, e2, rcond=None)
    resid = e2 - A @ coef
    return {"bins": rows, "slope_err2_on_Dg": float(coef[0]), "intercept": float(coef[1]),
            "corr_resid_U": pearson(resid, U), "spearman_resid_U": spearman(resid, U)}


# ============================================================================
# 5. The full per-signal scorecard
# ============================================================================
def scorecard(stream, name, u_val, u_test, A, B, positive):
    """stream: dict with mu_val, y_val, mu_test, y_test, err_test (its own error
    stream). u_val/u_test: the signal (higher = less trusted). A,B: record-level
    masks over the validation queries. Both criteria on the same split."""
    from eval_uncertainty import ause
    mu_v, y_v, mu_t, y_t = stream["mu_val"], stream["y_val"], stream["mu_test"], stream["y_test"]
    err_t = np.abs(y_t - mu_t)
    out = {"signal": name, "positive_scale": bool(positive),
           "spearman": spearman(u_test, err_t), "ause": float(ause(u_test, err_t))}
    uv_s, ut_s = robust_standardise(u_val, u_test)
    fit = fit_affine_crps(uv_s, mu_v, y_v)
    out["affine_fit"] = fit
    out.update(gaussian_block(mu_t, apply_affine(fit, ut_s), y_t))
    out["conformal_AB"] = conformal_block(mu_v[A], y_v[A], u_val[A], mu_v[B], y_v[B], u_val[B],
                                          mu_t, y_t, u_test, positive)
    out["conformal_BA"] = conformal_block(mu_v[B], y_v[B], u_val[B], mu_v[A], y_v[A], u_val[A],
                                          mu_t, y_t, u_test, positive)
    out["conformal_legacy_doubleuse"] = legacy_double_use_block(mu_v, y_v, u_val, mu_t, y_t, u_test)
    return out


def scorecard_scale(stream, name, s_val, s_test, A, B):
    """Scorecard for a scale that is ALREADY in the units of the prediction and
    was fitted on the full validation split (the decomposition scale): ranking,
    CRPS/coverage as is, and the conformal wrapper refitted on the A/B halves is
    handled by the caller (it needs the raw ingredients)."""
    from eval_uncertainty import ause
    mu_t, y_t = stream["mu_test"], stream["y_test"]
    err_t = np.abs(y_t - mu_t)
    out = {"signal": name, "positive_scale": True,
           "spearman": spearman(s_test, err_t), "ause": float(ause(s_test, err_t))}
    out.update(gaussian_block(mu_t, s_test, y_t))
    return out
