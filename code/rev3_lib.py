"""rev3_lib -- pieces for DECLARED_REV3_DEPTH on top of rev1_lib.

  * hcp_q / hcp_block      : record-level (hierarchical) split conformal, the
                             procedure of rev5 (score_rev2.hcp_q, copied verbatim)
  * fit_decomp_multi       : s^2 = a D + b U + c + sum_l b_l U_l, all >= 0, CRPS fit
  * propagate              : carry per-token encoder signals to the query with the
                             decode layer's token weights
  * thinning_depth         : thinning ratios per Levy layer, re-encoded and frozen
"""
from __future__ import annotations
import math
import numpy as np
import torch
from scipy.optimize import minimize

import rev1_lib as L


# ---------------------------------------------------------------------------
# record-level split conformal (Lee, Barber & Willett 2023), as in rev5
# ---------------------------------------------------------------------------
def hcp_q(R, rid, alpha):
    _, inv, cnt = np.unique(rid, return_inverse=True, return_counts=True)
    K = len(cnt)
    w = 1.0 / ((K + 1) * cnt[inv])
    o = np.argsort(R, kind="stable")
    cw = np.cumsum(w[o])
    j = np.searchsorted(cw, 1 - alpha - 1e-12)
    return float(R[o][j]) if j < len(R) else float("inf")


def record_avg(covered, rid):
    _, inv, cnt = np.unique(rid, return_inverse=True, return_counts=True)
    return float((np.bincount(inv, weights=covered.astype(float), minlength=len(cnt)) / cnt).mean())


def _metrics(mu_t, s_t, y_t, rid_t, mult, alpha):
    if not np.isfinite(mult):
        return {"coverage": 1.0, "coverage_record": 1.0, "median_width": float("inf"),
                "mean_width": float("inf"), "interval_score": float("inf")}
    m = L.interval_metrics(mu_t, s_t, y_t, mult, alpha)
    lo, hi = mu_t - mult * s_t, mu_t + mult * s_t
    m["coverage_record"] = record_avg((y_t >= lo) & (y_t <= hi), rid_t)
    return m


def hcp_block(u_v, mu_v, y_v, rid_v, u_t, mu_t, y_t, rid_t, A, positive):
    """Affine scale fitted by CRPS on half F, HCP quantile on half Q, both orders;
    parameter-free variant when the signal is a positive scale."""
    out = {}
    for tag, (F_, Q_) in {"AB": (A, ~A), "BA": (~A, A)}.items():
        uf_s, _ = L.robust_standardise(u_v[F_], u_v[F_])
        _, uq_s = L.robust_standardise(u_v[F_], u_v[Q_])
        _, ut_s = L.robust_standardise(u_v[F_], u_t)
        fit = L.fit_affine_crps(uf_s, mu_v[F_], y_v[F_])
        s_q, s_t = L.apply_affine(fit, uq_s), L.apply_affine(fit, ut_s)
        R_q = np.abs(y_v[Q_] - mu_v[Q_]) / s_q
        blk = {}
        for alpha in L.ALPHAS:
            k = f"conf@{int(round((1 - alpha) * 100))}"
            blk[k] = _metrics(mu_t, s_t, y_t, rid_t, hcp_q(R_q, rid_v[Q_], alpha), alpha)
            if positive:
                uq_p, ut_p = np.maximum(u_v[Q_], 1e-9), np.maximum(u_t, 1e-9)
                blk[k + "_paramfree"] = _metrics(mu_t, ut_p, y_t, rid_t,
                                                 hcp_q(np.abs(y_v[Q_] - mu_v[Q_]) / uq_p, rid_v[Q_], alpha), alpha)
        out[tag] = blk
    return out


def hcp_block_scale(fit_fn, apply_fn, parts_v, mu_v, y_v, rid_v, parts_t, mu_t, y_t, rid_t, A):
    """HCP wrapper for a scale fitted by fit_fn(parts_v_half, mu, y) -> fit, applied by apply_fn(fit, parts)."""
    out = {}
    for tag, (F_, Q_) in {"AB": (A, ~A), "BA": (~A, A)}.items():
        fitF = fit_fn([p[F_] for p in parts_v], mu_v[F_], y_v[F_])
        s_q, s_t = apply_fn(fitF, [p[Q_] for p in parts_v]), apply_fn(fitF, parts_t)
        R_q = np.abs(y_v[Q_] - mu_v[Q_]) / s_q
        blk = {"fit": fitF}
        for alpha in L.ALPHAS:
            k = f"conf@{int(round((1 - alpha) * 100))}"
            blk[k] = _metrics(mu_t, s_t, y_t, rid_t, hcp_q(R_q, rid_v[Q_], alpha), alpha)
        out[tag] = blk
    return out


# ---------------------------------------------------------------------------
# multi-term decomposition scale  s^2 = a D + b U + c + sum_l b_l U_l
# ---------------------------------------------------------------------------
def fit_decomp_multi(parts, mu, y):
    """parts = [D, U, U_1, ..., U_k] (each >= 0). Non-negative weights via exp(),
    each term divided by its calibration median; CRPS fit, several starts."""
    meds = [max(float(np.median(p)), 1e-12) for p in parts]
    P = [p / m for p, m in zip(parts, meds)]
    err = np.abs(y - mu); v = float(err.var()) if err.var() > 0 else 1.0
    k = len(parts)
    def s_of(th, PP):
        return np.sqrt(sum(math.exp(th[i]) * PP[i] for i in range(k)) + math.exp(th[k]) + 1e-12)
    f = lambda th: L.gauss_crps(mu, s_of(th, P), y).mean()
    inits = [np.log(np.full(k + 1, v / (k + 1))),
             np.log(np.array([v] + [1e-3 * v] * (k - 1) + [v / 4])),
             np.log(np.array([1e-3 * v] * k + [v]))]
    best = None
    for x0 in inits:
        r = minimize(f, x0=x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-8, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    return {"w": [float(math.exp(t)) for t in th[:k]], "c": float(math.exp(th[k])), "meds": meds,
            "cal_crps": float(best.fun)}


def decomp_multi_apply(fit, parts):
    s2 = sum(w * p / m for w, p, m in zip(fit["w"], parts, fit["meds"])) + fit["c"]
    return np.sqrt(s2 + 1e-12)


# ---------------------------------------------------------------------------
# carrying encoder-layer signals to the query
# ---------------------------------------------------------------------------
@torch.no_grad()
def propagate(W, tok_sig, key_mask):
    """W (B,m,n) decode token weights (head mean, rows sum to one over real tokens);
    tok_sig (B,n) per-token signal. -> (B,m) weighted mean over tokens."""
    s = tok_sig.masked_fill(~key_mask, 0.0)
    return torch.bmm(W, s.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# thinning identity per Levy layer (re-encoded and frozen keys)
# ---------------------------------------------------------------------------
@torch.no_grad()
def thinning_depth(model, dl, device, pis=(0.9, 0.7, 0.5, 0.3), draws=3, seed=0, max_batches=None):
    """For every Levy encoder block l and the decode layer: mean of
    Lambda^R / (pi Lambda) over (retained) queries, under
      re-encoded : the thinned context is re-encoded (the rev1 procedure)
      frozen     : each layer is re-evaluated on its UNTHINNED input with the
                   key mask thinned (the literal statement of Proposition 2)
    For encoder blocks the ratio is also reported for Lambda_noself, whose
    frozen-key expectation is exactly pi Lambda_noself; with the self term it is
    off by (1-pi) tau kappa_ii / Lambda_i."""
    model.eval()
    if hasattr(model.dec, "mode"):
        model.dec.mode = "mean"
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tb = [(i, b) for i, b in model.time_blocks() if b.kind == "levy"]
    keys = [f"enc{i}" for i, _ in tb] + ["dec"]
    acc = {str(pi): {f"{k}/{mode}{sfx}": [] for k in keys for mode in ("reenc", "frozen")
                     for sfx in ("", "_noself")} for pi in pis}
    for bi, batch in enumerate(dl):
        if max_batches is not None and bi >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        msk, omask = batch["q_mask"], batch["obs_mask"]
        _, _, sig0 = model(batch)
        base = {"dec": {"": sig0["Lambda"]}}
        frozen_in = {}
        for i, b in tb:
            base[f"enc{i}"] = {"": b.last_sig["Lambda"], "_noself": b.last_sig["Lambda_noself"]}
            frozen_in[f"enc{i}"] = (b, b.last_in, b.last_t)
        qf = model.tfour(batch["q_time"]) + model.var_emb(batch["q_var"])
        enc0 = model.encode(batch)
        for pi in pis:
            for _ in range(draws):
                keep = (torch.rand(omask.shape, generator=gen) < pi).to(device)
                km = omask & keep
                empty = km.sum(1) == 0
                if empty.any():
                    first = omask.float().argmax(1)
                    km[empty, first[empty]] = True
                # re-encoded
                b2 = dict(batch); b2["obs_mask"] = km
                _, _, s = model(b2)
                o = acc[str(pi)]
                o["dec/reenc"].append((s["Lambda"][msk] / (pi * base["dec"][""][msk] + 1e-12)).cpu().numpy())
                for i, b in tb:
                    sel = km                                      # retained query tokens only
                    for sfx, key in (("", "Lambda"), ("_noself", "Lambda_noself")):
                        o[f"enc{i}/reenc{sfx}"].append((b.last_sig[key][sel] / (pi * base[f"enc{i}"][sfx][sel] + 1e-12)).cpu().numpy())
                # frozen keys: same inputs, thinned key mask
                _, sd = model.dec(qf, batch["q_time"], enc0, batch["obs_time"], key_mask=km)
                o["dec/frozen"].append((sd["Lambda"][msk] / (pi * base["dec"][""][msk] + 1e-12)).cpu().numpy())
                for i, b in tb:
                    _, h_in, t_in = frozen_in[f"enc{i}"]
                    _, sl = b.attn(h_in, t_in, h_in, t_in, key_mask=km)
                    diag = b.self_term(h_in)
                    lam_ns = (sl["Lambda"] - b.attn.tau * diag).clamp_min(1e-12)
                    o[f"enc{i}/frozen"].append((sl["Lambda"][km] / (pi * base[f"enc{i}"][""][km] + 1e-12)).cpu().numpy())
                    o[f"enc{i}/frozen_noself"].append((lam_ns[km] / (pi * base[f"enc{i}"]["_noself"][km] + 1e-12)).cpu().numpy())
                # the decode layer has no self term
                o["dec/reenc_noself"].append(o["dec/reenc"][-1]); o["dec/frozen_noself"].append(o["dec/frozen"][-1])
        # restore the blocks' stored inputs for later callers
        model(batch)
    res = {}
    for pi, o in acc.items():
        res[pi] = {}
        for k, v in o.items():
            r = np.concatenate(v) if v else np.array([np.nan])
            res[pi][k] = {"mean_ratio": float(np.nanmean(r)), "median_ratio": float(np.nanmedian(r)),
                          "q05": float(np.nanquantile(r, .05)), "q95": float(np.nanquantile(r, .95)), "n": int(r.size)}
    return res
