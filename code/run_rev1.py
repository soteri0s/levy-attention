"""run_rev1 -- the TMLR revision-1 re-evaluation (protocol: DECLARED_REV1.md).

One call = one (dataset, seed). It re-measures the paper's interpolation suite
(Tables 3/4/5 of the submission) under BOTH criteria on the same split, with
the additions the reviewer asked for:

  R1  conformal wrapper with a record-level A/B split of the validation set
      (scale on A, quantile on B; both orders), a parameter-free variant, and
      the submitted double-use protocol kept for the appendix
  R2  every estimator that yields a per-query scale scored on ranking
      (Spearman/AUSE) AND calibration (CRPS, Gaussian coverage, conformal
      width / interval score) -- same checkpoints, same queries
  R3  softmax read-outs given the Levy rule: 1/Z, entropy, dispersion, Kish,
      sqrt(dispersion/Z), sqrt(dispersion * sum w^2), on the paper's cosine
      control AND a standard dot-product control (R7); cross-model scoring
  R4  rank-dilution ingredients
  R5  head-projected disagreement D_g and sigma_g; decomposition scales
      s^2 = a D + b U + c
  R6  thinning identity E[Lambda^pi] = pi Lambda

Usage
  python run_rev1.py --selftest                      # no data, no GPU, ~1 min
  python run_rev1.py --fast                          # synthetic smoke run, CPU ok
  python run_rev1.py --dataset physionet --seed 0    # ~30-40 min on a 4090
  python run_rev1.py --dataset ushcn     --seed 0    # ~15-20 min
  python score_rev1.py                               # tables from all JSONs

Outputs: rev1_<dataset>_seed<k>.json (all metrics) and
         rev1_<dataset>_seed<k>_arrays.npz (every per-query array, so any
         later analysis needs no GPU).
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import PilotModel
from train_pilot import train
from eval_uncertainty import ause
from run_uq_baselines import CFG
from run_stdfill import heuristics_stream
from run_laplace import phis_and_targets
from run_betanll import BetaNLLModel
from tnp_baseline import TNPD
from data_physionet import InterpolationDataset, VARS
import rev1_lib as L

# ---------------------------------------------------------------------------
# constants (fingerprinted; the scorer refuses to mix runs with different ones)
# ---------------------------------------------------------------------------
CONST = dict(
    epochs=60, bs=64, lr=3e-4, ens=5, mc_passes=20, k_draw=8, target_frac=0.3,
    alphas=list(L.ALPHAS), thinning_pis=[0.9, 0.7, 0.5, 0.3], thinning_draws=3,
    posthoc_epochs=20, posthoc_lr=1e-3, ddu_comp=20, ddu_proj=32, ddu_nfit=200_000,
    laplace_taus="logspace(-3,4,15)", tnp_epochs=60, split_seed_offset=12345,
    cfg=CFG, version="rev1-2026-09-27",
)
FINGERPRINT = hashlib.sha1(json.dumps(CONST, sort_keys=True).encode()).hexdigest()[:12]

# signal registry: name -> (positive std-like scale?)  per stream kind
LEVY_SIGNALS = {"sigma": True, "trSigmaV": False, "sqrt_trSigmaV": True, "U": False, "sqrt_U": True,
                "Dg": False, "sqrt_Dg": True, "sigma_g": True, "k_draw": True, "mc_dropout": True,
                "ddu": False, "posthoc": True, "laplace": True,
                "dt_same": False, "dt_any": False, "cnt_same_neg": False, "dens_win_neg": False}
SOFT_SIGNALS = {"partition": False, "entropy": False, "vdisp": False, "sqrt_vdisp": True,
                "kish": False, "sqrtDZ": True, "sqrtDkish": True}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def synth_records(n_rec=160, n_vars=8, seed=0):
    """Small synthetic IMTS in the loader's (t, var, value) format, for --fast."""
    rng = np.random.RandomState(seed)
    recs = []
    for _ in range(n_rec):
        s = rng.randint(40, 200)
        t = np.sort(rng.rand(s)).astype(np.float32)
        v = rng.randint(0, n_vars, s).astype(np.int64)
        ph = rng.rand(n_vars, 3) * 2 * np.pi; fr = rng.rand(n_vars, 3) * 6 + 1
        x = np.zeros(s, np.float32)
        for j in range(n_vars):
            sel = v == j
            x[sel] = (np.sin(fr[j, 0] * t[sel] + ph[j, 0]) + 0.5 * np.sin(fr[j, 1] * t[sel] + ph[j, 1])
                      + 0.25 * np.sin(fr[j, 2] * t[sel] + ph[j, 2]) + 0.2 * rng.randn(sel.sum()))
        recs.append((t, v, x))
    idx = rng.permutation(n_rec)
    n_tr, n_va = int(0.7 * n_rec), int(0.15 * n_rec)
    splits = {"train": [recs[i] for i in idx[:n_tr]], "val": [recs[i] for i in idx[n_tr:n_tr + n_va]],
              "test": [recs[i] for i in idx[n_tr + n_va:]]}
    mean = np.zeros(n_vars, np.float32); std = np.ones(n_vars, np.float32)
    return splits, mean, std, n_vars


def make_data(dataset, seed, bs):
    if dataset == "synth":
        splits, mean, std, n_vars = synth_records(seed=seed)
    elif dataset == "physionet":
        from data_physionet import load_all
        splits, mean, std = load_all(seed=seed); n_vars = len(VARS)
    elif dataset == "ushcn":
        from data_ushcn_interp import load_ushcn, N_VARS_USHCN
        splits, mean, std = load_ushcn(seed=seed); n_vars = N_VARS_USHCN
    else:
        raise ValueError(dataset)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=CONST["target_frac"],
                                                seed=seed, resample_each_epoch=res)
    tr, va, te = mk(splits["train"], True), mk(splits["val"], False), mk(splits["test"], False)
    return tr, va, te, DataLoader(va, batch_size=bs), DataLoader(te, batch_size=bs), n_vars


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------
def _rid(batch, offset):
    B, m = batch["q_mask"].shape
    return (torch.arange(B, device=batch["q_mask"].device)[:, None].expand(B, m) + offset)[batch["q_mask"]]


@torch.no_grad()
def collect_levy(model, dl, device, mc_passes, k_draw):
    model.eval(); model.dec.mode = "mean"
    acc = {k: [] for k in ["mu", "y", "rid", "Lambda", "U", "trSigmaV", "sigma", "Dg", "sigma_g",
                           "Lambda_minhead", "k_draw", "mc_dropout"]}
    off = 0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["q_mask"]
        mu, _, sig = model(batch)
        acc["mu"].append(mu[m].cpu().numpy()); acc["y"].append(batch["q_val"][m].cpu().numpy())
        acc["rid"].append(_rid(batch, off).cpu().numpy()); off += m.shape[0]
        for k in ("Lambda", "U", "trSigmaV", "sigma"):
            acc[k].append(sig[k][m].cpu().numpy())
        with torch.enable_grad():
            pr = L.levy_projected(model, batch)
        assert torch.allclose(pr["mu"], mu, atol=1e-4, rtol=1e-3), "projected path disagrees with forward"
        for k in ("Dg", "sigma_g", "Lambda_minhead"):
            acc[k].append(pr[k][m].cpu().numpy())
        enc = model.encode(batch)
        qf = model.tfour(batch["q_time"]) + model.var_emb(batch["q_var"])
        _, spread = model.dec.k_draw_spread(qf, batch["q_time"], enc, batch["obs_time"],
                                           key_mask=batch["obs_mask"], K=k_draw)
        acc["k_draw"].append(spread[m].cpu().numpy())
        preds = []
        model.train(); model.dec.mode = "mean"
        for _ in range(mc_passes):
            mu_i, _, _ = model(batch)
            preds.append(mu_i[m].cpu().numpy())
        model.eval()
        acc["mc_dropout"].append(np.std(np.stack(preds), 0))
    return {k: np.concatenate(v) for k, v in acc.items()}


@torch.no_grad()
def collect_softmax(model, dl, device):
    model.eval()
    acc = {k: [] for k in ["mu", "y", "rid", "partition", "entropy", "vdisp", "kish", "sqrtDZ", "sqrtDkish"]}
    off = 0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["q_mask"]
        mu, _, sig = model(batch)
        acc["mu"].append(mu[m].cpu().numpy()); acc["y"].append(batch["q_val"][m].cpu().numpy())
        acc["rid"].append(_rid(batch, off).cpu().numpy()); off += m.shape[0]
        for k in ("partition", "entropy", "vdisp", "kish", "sqrtDZ", "sqrtDkish"):
            acc[k].append(sig[k][m].cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items()}


@torch.no_grad()
def collect_head(model, dl, device):
    model.eval()
    mus, ys, ss = [], [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["q_mask"]
        mu, _, _ = model(batch)
        mus.append(mu[m].cpu().numpy()); ys.append(batch["q_val"][m].cpu().numpy())
        ss.append(model.head_uncertainty(batch)[m].cpu().numpy())
    return {"mu": np.concatenate(mus), "y": np.concatenate(ys), "sigma": np.concatenate(ss)}


@torch.no_grad()
def collect_point(model, dl, device):
    model.eval()
    mus, ys = [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["q_mask"]
        mu, _, _ = model(batch)
        mus.append(mu[m].cpu().numpy()); ys.append(batch["q_val"][m].cpu().numpy())
    return np.concatenate(mus), np.concatenate(ys)


@torch.no_grad()
def collect_tnp(model, dl, device):
    model.eval()
    mus, ys, ss = [], [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["q_mask"]
        mu, sigma = model(batch)
        mus.append(mu[m].cpu().numpy()); ys.append(batch["q_val"][m].cpu().numpy()); ss.append(sigma[m].cpu().numpy())
    return {"mu": np.concatenate(mus), "y": np.concatenate(ys), "sigma": np.concatenate(ss)}


# ---------------------------------------------------------------------------
# fitted-on-base estimators (val + test)
# ---------------------------------------------------------------------------
@torch.no_grad()
def ddu_fit_apply(model, tr, dls, device, bs, n_fit, n_comp, d_proj):
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    model.eval(); tr.set_epoch(0)
    feats = []
    for batch in DataLoader(tr, batch_size=bs):
        batch = {k: v.to(device) for k, v in batch.items()}
        model(batch); feats.append(model.last_features[batch["q_mask"]].cpu().numpy())
        if sum(f.shape[0] for f in feats) > n_fit:
            break
    Fm = np.concatenate(feats)[:n_fit]
    d_proj = min(d_proj, Fm.shape[1], max(2, Fm.shape[0] - 1))
    n_comp = min(n_comp, max(1, Fm.shape[0] // 50))
    pca = PCA(n_components=d_proj).fit(Fm)
    gmm = GaussianMixture(n_components=n_comp, covariance_type="full", reg_covar=1e-4,
                          random_state=0).fit(pca.transform(Fm))
    outs = []
    for dl in dls:
        o = []
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(batch)
            o.append(-gmm.score_samples(pca.transform(model.last_features[batch["q_mask"]].cpu().numpy())))
        outs.append(np.concatenate(o))
    return outs


def posthoc_fit_apply(model, tr, dls, device, bs, epochs, lr):
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        tr.set_epoch(ep)
        for batch in DataLoader(tr, batch_size=bs, shuffle=True, num_workers=2):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                mu, _, _ = model(batch); feat = model.last_features
            logv = head(feat).squeeze(-1).clamp(-8, 6)
            m = batch["q_mask"]
            nll = 0.5 * (logv + (mu - batch["q_val"]) ** 2 / logv.exp())
            loss = (nll * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval(); outs = []
    with torch.no_grad():
        for dl in dls:
            o = []
            for batch in dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                model(batch)
                s = (0.5 * head(model.last_features).squeeze(-1).clamp(-8, 6)).exp()
                o.append(s[batch["q_mask"]].cpu().numpy())
            outs.append(np.concatenate(o))
    for p in model.parameters():
        p.requires_grad_(True)
    return outs


def laplace_fit_apply(model, tr, va_dl, te_dl, device, bs):
    tr.set_epoch(0)
    Ptr, Ytr, MUtr = phis_and_targets(model, tr, device, bs)
    Pva, Yva, MUva = phis_and_targets(model, va_dl, device, is_dl=True)
    Pte, _, _ = phis_and_targets(model, te_dl, device, is_dl=True)
    s2 = float(np.maximum((Ytr - MUtr).var(), 1e-6))
    G = (Ptr.T @ Ptr) / s2
    best = (None, np.inf, None)
    for tau in np.logspace(-3, 4, 15):
        Lc = np.linalg.cholesky(G + tau * np.eye(G.shape[0]))
        W = np.linalg.solve(Lc, Pva.T)
        pvar = s2 + (W ** 2).sum(0)
        nll = float(0.5 * (np.log(2 * np.pi * pvar) + (Yva - MUva) ** 2 / pvar).mean())
        if nll < best[1]:
            best = (float(tau), nll, Lc)
    tau, _, Lc = best
    out = []
    for P in (Pva, Pte):
        W = np.linalg.solve(Lc, P.T)
        out.append(np.sqrt(s2 + (W ** 2).sum(0)))
    return out, tau


# ---------------------------------------------------------------------------
# scoring helpers
# ---------------------------------------------------------------------------
def stream_of(d_val, d_test):
    return {"mu_val": d_val["mu"], "y_val": d_val["y"], "mu_test": d_test["mu"], "y_test": d_test["y"],
            "err_test": np.abs(d_test["y"] - d_test["mu"])}


def score_signals(stream, sig_val, sig_test, registry, A, B):
    return {name: L.scorecard(stream, name, sig_val[name], sig_test[name], A, B, pos)
            for name, pos in registry.items() if name in sig_val and name in sig_test}


def decomposition_scales(stream, lv, lt, A, B):
    """s^2 = a D + b U + c with D in {Dg, trSigmaV}; full-val fit for CRPS/coverage,
    A/B refit for the conformal wrapper."""
    out = {}
    for dname in ("Dg", "trSigmaV"):
        fit, s_v, s_t = L.fit_decomp_crps(lv[dname], lv["U"], lv["mu"], lv["y"], lt[dname], lt["U"])
        card = L.scorecard_scale(stream, f"decomp[{dname},U]", s_v, s_t, A, B)
        card["fit"] = fit
        for tag, (F_, Q_) in {"conformal_AB": (A, B), "conformal_BA": (B, A)}.items():
            fitF, _, s_tF = L.fit_decomp_crps(lv[dname][F_], lv["U"][F_], lv["mu"][F_], lv["y"][F_],
                                              lt[dname], lt["U"])
            s_q = L.decomp_apply(fitF, lv[dname][Q_], lv["U"][Q_])
            R_q = np.abs(lv["y"][Q_] - lv["mu"][Q_]) / s_q
            block = {"fit": fitF}
            for alpha in L.ALPHAS:
                block[f"conf@{int(round((1-alpha)*100))}"] = L.interval_metrics(
                    lt["mu"], s_tF, lt["y"], L.conformal_q(R_q, alpha), alpha)
            card[tag] = block
        out[card["signal"]] = card
    return out


def cross_model(levy_t, soft_t, dot_t):
    """Ranking only: each model's signals against the OTHER models' errors on the
    same test queries (identical masking seed -> identical query set)."""
    def rank(u, err):
        return {"spearman": L.spearman(u, err), "ause": float(ause(u, err))}
    e_l = np.abs(levy_t["y"] - levy_t["mu"]); e_s = np.abs(soft_t["y"] - soft_t["mu"])
    assert np.allclose(levy_t["y"], soft_t["y"]), "query sets differ between models"
    out = {"levy_signals_vs_softmax_err": {k: rank(levy_t[k], e_s) for k in ("sigma", "trSigmaV", "U", "Dg", "sigma_g")},
           "softmax_signals_vs_levy_err": {k: rank(soft_t[k], e_l) for k in SOFT_SIGNALS},
           "softmax_signals_vs_own_err": {k: rank(soft_t[k], e_s) for k in SOFT_SIGNALS},
           "levy_signals_vs_own_err": {k: rank(levy_t[k], e_l) for k in ("sigma", "trSigmaV", "U", "Dg", "sigma_g")},
           "err_corr_levy_softmax": L.pearson(e_l, e_s)}
    if dot_t is not None:
        e_d = np.abs(dot_t["y"] - dot_t["mu"])
        assert np.allclose(levy_t["y"], dot_t["y"])
        out["levy_signals_vs_dot_err"] = {k: rank(levy_t[k], e_d) for k in ("sigma", "trSigmaV", "U", "Dg", "sigma_g")}
        out["dot_signals_vs_levy_err"] = {k: rank(dot_t[k], e_l) for k in SOFT_SIGNALS}
        out["dot_signals_vs_own_err"] = {k: rank(dot_t[k], e_d) for k in SOFT_SIGNALS}
        out["err_corr_levy_dot"] = L.pearson(e_l, e_d)
    return out


# ---------------------------------------------------------------------------
# main run
# ---------------------------------------------------------------------------
def run(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    C = dict(CONST)
    if args.fast:
        C.update(epochs=1, ens=2, mc_passes=3, k_draw=3, posthoc_epochs=1, tnp_epochs=1, ddu_nfit=2000, bs=16)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr, va, te, va_dl, te_dl, n_vars = make_data(args.dataset, args.seed, C["bs"])
    t0 = time.time(); T = {}
    R = {"dataset": args.dataset, "seed": args.seed, "fingerprint": FINGERPRINT, "constants": C,
         "fast": bool(args.fast), "n_val_records": len(va), "n_test_records": len(te)}
    arrays = {}

    def tick(name):
        T[name] = round((time.time() - t0) / 60, 2); print(f"[{args.dataset} s{args.seed}] {name} done @ {T[name]} min", flush=True)

    # ---- 1. Levy base -----------------------------------------------------
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    base = PilotModel(n_vars, **CFG).to(device)
    R["levy_val_mse"] = train(base, tr, va, C["epochs"], C["bs"], C["lr"], device, f"levy{args.seed}")
    lv = collect_levy(base, va_dl, device, C["mc_passes"], C["k_draw"])
    lt = collect_levy(base, te_dl, device, C["mc_passes"], C["k_draw"])
    for d in (lv, lt):
        d["sqrt_trSigmaV"] = np.sqrt(np.maximum(d["trSigmaV"], 0)); d["sqrt_U"] = np.sqrt(np.maximum(d["U"], 0))
        d["sqrt_Dg"] = np.sqrt(np.maximum(d["Dg"], 0))
    R["levy_test_mae"] = float(np.abs(lt["y"] - lt["mu"]).mean())
    R["lambda_quantiles_test"] = {str(q): float(np.quantile(1 / np.maximum(lt["U"], 1e-12), q)) for q in (0, .01, .05, .5, .95, 1)}
    tick("levy")

    # ---- 2. fitted-on-base estimators ---------------------------------------
    lv["ddu"], lt["ddu"] = ddu_fit_apply(base, tr, (va_dl, te_dl), device, C["bs"], C["ddu_nfit"], C["ddu_comp"], C["ddu_proj"])
    lv["posthoc"], lt["posthoc"] = posthoc_fit_apply(base, tr, (va_dl, te_dl), device, C["bs"], C["posthoc_epochs"], C["posthoc_lr"])
    (lv["laplace"], lt["laplace"]), R["laplace_tau"] = laplace_fit_apply(base, tr, va_dl, te_dl, device, C["bs"])
    hv, ht = heuristics_stream(va_dl, device), heuristics_stream(te_dl, device)
    lv.update(hv); lt.update(ht)
    tick("fitted")

    # ---- 3. controls ------------------------------------------------------------
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    soft = L.install_control(PilotModel(n_vars, **{**CFG, "variant": "softmax"}), "softmax").to(device)
    R["softmax_val_mse"] = train(soft, tr, va, C["epochs"], C["bs"], C["lr"], device, f"soft{args.seed}")
    sv, st = collect_softmax(soft, va_dl, device), collect_softmax(soft, te_dl, device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dot = L.install_control(PilotModel(n_vars, **{**CFG, "variant": "softmax"}), "dotsoftmax").to(device)
    R["dotsoftmax_val_mse"] = train(dot, tr, va, C["epochs"], C["bs"], C["lr"], device, f"dot{args.seed}")
    dv, dt = collect_softmax(dot, va_dl, device), collect_softmax(dot, te_dl, device)
    for d in (sv, st, dv, dt):
        d["sqrt_vdisp"] = np.sqrt(np.maximum(d["vdisp"], 0))
    R["softmax_test_mae"] = float(np.abs(st["y"] - st["mu"]).mean())
    R["dotsoftmax_test_mae"] = float(np.abs(dt["y"] - dt["mu"]).mean())
    tick("controls")

    # ---- 4. trained heads, ensemble, TNP -------------------------------------
    heads = {}
    for name, cls in (("nll", PilotModel), ("betanll", BetaNLLModel)):
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        mdl = cls(n_vars, **{**CFG, "head_mode": "nll"}).to(device)
        train(mdl, tr, va, C["epochs"], C["bs"], C["lr"], device, f"{name}{args.seed}")
        heads[name] = (collect_head(mdl, va_dl, device), collect_head(mdl, te_dl, device))
        del mdl
    pv, pt = [], []
    for k in range(C["ens"]):
        torch.manual_seed(1000 * args.seed + 100 + k); np.random.seed(1000 * args.seed + 100 + k)
        mdl = PilotModel(n_vars, **CFG).to(device)
        train(mdl, tr, va, C["epochs"], C["bs"], C["lr"], device, f"ens{args.seed}.{k}")
        mv, yv = collect_point(mdl, va_dl, device); mt, yt = collect_point(mdl, te_dl, device)
        pv.append(mv); pt.append(mt); del mdl
    Pv, Pt = np.stack(pv), np.stack(pt)
    ens_v = {"mu": Pv.mean(0), "y": yv, "spread": Pv.std(0)}
    ens_t = {"mu": Pt.mean(0), "y": yt, "spread": Pt.std(0)}
    tnp_v = tnp_t = None
    if not args.skip_tnp:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        tnp = TNPD(n_vars, d_model=CFG["dim"], enc_layers=CFG["enc_layers"], heads=CFG["heads"]).to(device)
        from run_tnp import train_tnp
        train_tnp(tnp, tr, va, C["tnp_epochs"], C["bs"], C["lr"], device, f"tnp{args.seed}")
        tnp_v, tnp_t = collect_tnp(tnp, va_dl, device), collect_tnp(tnp, te_dl, device)
        del tnp
    tick("paid")

    # ---- 5. scoring ----------------------------------------------------------
    A, B = L.record_split(lv["rid"], args.seed)
    R["split_AB"] = {"n_A": int(A.sum()), "n_B": int(B.sum()), "n_val": int(len(A)), "n_test": int(len(lt["y"]))}
    S = {}
    S["levy"] = score_signals(stream_of(lv, lt), lv, lt, LEVY_SIGNALS, A, B)
    S["levy"].update(decomposition_scales(stream_of(lv, lt), lv, lt, A, B))
    S["softmax"] = score_signals(stream_of(sv, st), sv, st, SOFT_SIGNALS, A, B)
    S["dotsoftmax"] = score_signals(stream_of(dv, dt), dv, dt, SOFT_SIGNALS, A, B)
    for name, (hv_, ht_) in heads.items():
        S[name] = score_signals(stream_of(hv_, ht_), hv_, ht_, {"sigma": True}, A, B)
    S["ensemble"] = score_signals(stream_of(ens_v, ens_t), ens_v, ens_t, {"spread": True}, A, B)
    if tnp_v is not None:
        S["tnp"] = score_signals(stream_of(tnp_v, tnp_t), tnp_v, tnp_t, {"sigma": True}, A, B)
    R["scores"] = S
    R["stream_mae"] = {"levy": R["levy_test_mae"], "softmax": R["softmax_test_mae"], "dotsoftmax": R["dotsoftmax_test_mae"],
                       **{n: float(np.abs(ht_["y"] - ht_["mu"]).mean()) for n, (hv_, ht_) in heads.items()},
                       "ensemble": float(np.abs(ens_t["y"] - ens_t["mu"]).mean())}
    if tnp_t is not None:
        R["stream_mae"]["tnp"] = float(np.abs(tnp_t["y"] - tnp_t["mu"]).mean())
    R["cross_model"] = cross_model(lt, st, dt)
    e_l = np.abs(lt["y"] - lt["mu"]); e_s = np.abs(st["y"] - st["mu"]); e_d = np.abs(dt["y"] - dt["mu"])
    R["dilution"] = {"levy[trSigmaV,U]": L.dilution(lt["trSigmaV"], lt["U"], e_l),
                     "levy[Dg,U]": L.dilution(lt["Dg"], lt["U"], e_l),
                     "softmax[vdisp,partition]": L.dilution(st["vdisp"], st["partition"], e_s),
                     "dotsoftmax[vdisp,partition]": L.dilution(dt["vdisp"], dt["partition"], e_d)}
    R["reliability"] = {"levy[Dg]": L.reliability(lt["Dg"], lt["U"], e_l),
                        "levy[trSigmaV]": L.reliability(lt["trSigmaV"], lt["U"], e_l)}
    R["thinning"] = L.thinning_check(base, te_dl, device, tuple(C["thinning_pis"]), C["thinning_draws"], args.seed,
                                     max_batches=3 if args.fast else None)
    tick("scoring")

    # ---- 6. save -------------------------------------------------------------
    R["timing_min"] = T; R["minutes"] = round((time.time() - t0) / 60, 2)
    tag = f"rev1_{args.dataset}_seed{args.seed}" + ("_fast" if args.fast else "")
    with open(os.path.join(args.out_dir, tag + ".json"), "w") as f:
        json.dump(R, f, indent=1)
    for pref, d in (("levy_val", lv), ("levy_test", lt), ("soft_val", sv), ("soft_test", st),
                    ("dot_val", dv), ("dot_test", dt), ("ens_val", ens_v), ("ens_test", ens_t)):
        for k, v in d.items():
            arrays[f"{pref}/{k}"] = np.asarray(v)
    for name, (hv_, ht_) in heads.items():
        for k, v in hv_.items(): arrays[f"{name}_val/{k}"] = v
        for k, v in ht_.items(): arrays[f"{name}_test/{k}"] = v
    if tnp_v is not None:
        for k, v in tnp_v.items(): arrays[f"tnp_val/{k}"] = v
        for k, v in tnp_t.items(): arrays[f"tnp_test/{k}"] = v
    arrays["split_A"] = A
    np.savez_compressed(os.path.join(args.out_dir, tag + "_arrays.npz"), **arrays)
    print(f"REV1_{args.dataset.upper()}_SEED{args.seed}_DONE ({R['minutes']} min) fingerprint {FINGERPRINT}", flush=True)
    return R


# ---------------------------------------------------------------------------
# selftests (no data, no GPU)
# ---------------------------------------------------------------------------
def selftest():
    import math
    from scipy.stats import norm
    torch.manual_seed(0); np.random.seed(0)
    rng = np.random.RandomState(0)
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
        ok = ok and bool(cond)

    # T1: projected path reproduces forward; head-mean of per-head trS equals sig
    n_vars = 6
    model = PilotModel(n_vars, **CFG).eval()
    B, n, m = 3, 40, 7
    batch = {"obs_time": torch.rand(B, n), "obs_var": torch.randint(0, n_vars, (B, n)),
             "obs_val": torch.randn(B, n), "obs_mask": torch.rand(B, n) < 0.9,
             "q_time": torch.rand(B, m), "q_var": torch.randint(0, n_vars, (B, m)),
             "q_val": torch.randn(B, m), "q_mask": torch.rand(B, m) < 0.8}
    with torch.no_grad():
        mu, _, sig = model(batch)
    pr = L.levy_projected(model, batch)
    check("T1a projected mu == forward mu", torch.allclose(pr["mu"], mu, atol=1e-5), f"max|d|={float((pr['mu']-mu).abs().max()):.2e}")
    check("T1b per-head trSigmaV mean == layer signal", torch.allclose(pr["trS_check"], sig["trSigmaV"], atol=1e-5, rtol=1e-4))
    check("T1c per-head Lambda mean == layer signal", torch.allclose(pr["Lambda_check"], sig["Lambda"], atol=1e-4, rtol=1e-4))

    # T2: with a LINEAR head, D_g equals w^T Sigma_V w computed explicitly, and the
    #     Proposition's two identities hold by Monte Carlo (A1 target = one more draw)
    dec = model.dec
    with torch.no_grad():
        enc = model.encode(batch)
        qf = model.tfour(batch["q_time"]) + model.var_emb(batch["q_var"])
        p_l, V, a_mean, Lam, tr_sig = L.levy_perhead(dec, qf, enc, batch["obs_time"], batch["obs_mask"])
    BH, mm, L_ = p_l.shape
    w = torch.randn(BH, dec.dh)
    Sig = torch.einsum("bml,bld,ble->bmde", p_l, V, V) - torch.einsum("bmd,bme->bmde", a_mean, a_mean)
    Dw_explicit = torch.einsum("bd,bmde,be->bm", w, Sig, w)
    u = torch.einsum("bd,bld->bl", w, V).unsqueeze(1).expand(BH, mm, L_)
    Dw_cheap = (p_l * u * u).sum(-1) - (torch.einsum("bd,bmd->bm", w, a_mean)) ** 2
    check("T2a cheap projection == explicit w^T Sigma_V w", torch.allclose(Dw_cheap, Dw_explicit, atol=1e-4, rtol=1e-4))
    # Monte Carlo: pick one (head, query); y = w.V(S)+c, S ~ p_l ; sampled operator a = mean over Poisson atoms
    b0, q0 = 0, int(batch["q_mask"][0].nonzero()[0])
    p = p_l[b0, q0].double().numpy(); p = p / p.sum(); lam = Lam[b0, q0].item()
    vals = (V[b0].double() @ w[b0].double()).numpy()             # w.V_l per cell
    mu0 = float((p * vals).sum()); Dw0 = float((p * vals ** 2).sum() - mu0 ** 2)
    N = 200_000
    ys = rng.choice(len(p), size=N, p=p)
    mse_target = float(((vals[ys] - mu0) ** 2).mean())
    check("T2b A1: E[(y-mu)^2] == w^T Sigma_V w", abs(mse_target / Dw0 - 1) < 0.03, f"ratio={mse_target/Dw0:.4f}")
    lam_cells = lam * p
    Z = rng.poisson(lam_cells, size=(N // 10, len(p)))
    tot = Z.sum(1); mean_val = np.where(tot > 0, (Z * vals).sum(1) / np.maximum(tot, 1), mu0)
    mse_op = float(((mean_val - mu0) ** 2).mean())
    phi = float(L._inv_z_given_pos(torch.tensor([lam], dtype=torch.float64))[0])
    check("T2c operator: E[(w.a-mu)^2] == w^T Sigma_V w * phi(Lambda)", abs(mse_op / (Dw0 * phi) - 1) < 0.05,
          f"ratio={mse_op/(Dw0*phi):.4f} (Lambda={lam:.1f}, phi={phi:.4f})")

    # T3: thinning identity on the random model
    dl = [batch]
    th = L.thinning_check(model, dl, "cpu", pis=(0.7, 0.4), draws=40, seed=1)
    check("T3 E[Lambda^pi] == pi Lambda (40 draws)", all(abs(th[k]["mean_ratio_Lambda"] - 1) < 0.05 for k in th),
          str({k: round(v["mean_ratio_Lambda"], 3) for k, v in th.items()}))

    # T4: Kish read-out sanity on the softmax controls
    sm = L.install_control(PilotModel(n_vars, **{**CFG, "variant": "softmax"}), "softmax").eval()
    dm = L.install_control(PilotModel(n_vars, **{**CFG, "variant": "softmax"}), "dotsoftmax").eval()
    with torch.no_grad():
        _, _, s1 = sm(batch); _, _, s2 = dm(batch)
    nk = batch["obs_mask"].sum(1).float()
    check("T4a Kish 1/ESS >= 1/n_keys (cosine control)", bool((s1["kish"] >= 1.0 / nk[:, None] - 1e-6).all()))
    check("T4b Kish 1/ESS <= 1 (dot control)", bool((s2["kish"] <= 1 + 1e-6).all()))
    check("T4c sqrtDZ == sqrt(vdisp*partition) (head means differ only by Jensen; check ordering)",
          L.spearman(s1["sqrtDZ"].flatten().numpy(), np.sqrt(s1["vdisp"] * s1["partition"]).flatten().numpy()) > 0.95)

    # T5: conformal wrapper validity on i.i.d. Gaussian data (A/B and parameter-free)
    Nn = 40_000
    mu_v = rng.randn(Nn); u_v = np.exp(0.5 * rng.randn(Nn)); y_v = mu_v + u_v * rng.randn(Nn)
    mu_t = rng.randn(Nn); u_t = np.exp(0.5 * rng.randn(Nn)); y_t = mu_t + u_t * rng.randn(Nn)
    rid = np.repeat(np.arange(Nn // 20), 20)
    A, Bm = L.record_split(rid, 0)
    check("T5a record split is record-disjoint and balanced", len(set(rid[A]) & set(rid[Bm])) == 0 and abs(A.mean() - 0.5) < 0.05)
    blk = L.conformal_block(mu_v[A], y_v[A], u_v[A], mu_v[Bm], y_v[Bm], u_v[Bm], mu_t, y_t, u_t, True)
    covs = {k: blk[k]["coverage"] for k in blk if k.startswith("conf@") and "paramfree" not in k}
    covs_pf = {k: blk[k]["coverage"] for k in blk if "paramfree" in k}
    check("T5b A/B conformal coverage within 1pt of nominal", all(abs(v - int(k[5:7]) / 100) < 0.01 for k, v in covs.items()), str({k: round(v, 3) for k, v in covs.items()}))
    check("T5c parameter-free coverage within 1pt of nominal", all(abs(v - int(k[5:7]) / 100) < 0.01 for k, v in covs_pf.items()), str({k: round(v, 3) for k, v in covs_pf.items()}))
    # T5d: the scale fit recovers the true scale (a*u+b with b~0) and CRPS is below the point CRPS
    uv_s, ut_s = L.robust_standardise(u_v, u_t)
    fit = L.fit_affine_crps(uv_s, mu_v, y_v)
    crps_cal = L.gauss_crps(mu_t, L.apply_affine(fit, ut_s), y_t).mean(); crps_pt = np.abs(mu_t - y_t).mean()
    check("T5d calibrated CRPS < point CRPS on heteroscedastic data", crps_cal < 0.8 * crps_pt, f"{crps_cal:.3f} vs {crps_pt:.3f}")
    # T5e: decomposition fit recovers an additive truth
    D = np.exp(rng.randn(Nn)); U = np.exp(rng.randn(Nn)); s_true = np.sqrt(0.5 * D + 0.3 * U + 0.1)
    y2 = mu_v + s_true * rng.randn(Nn)
    fitd, s_fit, _ = L.fit_decomp_crps(D, U, mu_v, y2, D, U)
    check("T5e decomposition scale fit tracks the true scale (corr > 0.98)", L.pearson(s_fit, s_true) > 0.98, f"corr={L.pearson(s_fit, s_true):.4f}")

    # T6: metrics sanity
    e = np.abs(rng.randn(5000))
    check("T6a AUSE(oracle)=0", abs(ause(e, e)) < 1e-9)
    check("T6b AUSE(anti-oracle)>AUSE(random)", ause(-e, e) > ause(rng.rand(5000), e))
    lo, hi = np.zeros(10), np.ones(10); y0 = np.full(10, 0.5)
    check("T6c interval score of a covering unit interval == width", np.allclose(L.interval_score(lo, hi, y0, 0.1), 1.0))
    dil = L.dilution(np.exp(rng.randn(3000)), np.exp(rng.randn(3000)), np.exp(rng.randn(3000)))
    check("T6d dilution ingredients finite", all(np.isfinite(v) for v in dil.values() if isinstance(v, float)))
    # T6e: dilution lemma exact for Pearson-on-logs by construction
    x = rng.randn(20000); z = 0.5 * rng.randn(20000); l = 0.3 * x + rng.randn(20000)
    dl_ = L.dilution(np.exp(x), np.exp(z), np.exp(l))
    check("T6e lemma prediction == actual log-Pearson of the combined signal", abs(dl_["pred_corr_combined"] - dl_["actual_corr_combined"]) < 1e-9)

    print("SELFTEST", "PASSED" if ok else "FAILED", "| fingerprint", FINGERPRINT)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["physionet", "ushcn", "synth"], default="physionet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--fast", action="store_true", help="synthetic smoke run (forces --dataset synth)")
    ap.add_argument("--skip-tnp", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.fast:
        args.dataset = "synth"
    run(args)


if __name__ == "__main__":
    main()
