"""Complete the CRPS comparison: score every estimator that emits a predictive
distribution, not just the sampling ones.

The paper's tab:dist compares three read-outs of OUR model (deterministic mean,
K-draw sampling, val-calibrated Gaussian on sigma_hat) plus TNP-D. Missing, and
asked for by any reviewer: the estimators that BEAT us on error ranking and also
emit (mu, sigma) -- the Gaussian-NLL head, the beta-NLL head, the post-hoc
variance head on frozen features, and the deep ensemble. This script scores them
on the same closed-form Gaussian CRPS, on the same seeds, splits and masking.

Fairness: every method gets the SAME treatment we give ourselves -- an affine
scale s = a*sigma + b fitted once on the VALIDATION set by minimising Gaussian
CRPS, never on test. Methods whose sigma is already in output units are also
reported RAW (no calibration), so the comparison cannot be accused of helping
only the method that needs calibration.

PhysioNet 2012 interpolation, 30% masking (the setting of tab:unc_interp, where
our val-calibrated Gaussian reaches CRPS 0.232).

Output: results_crpsfull_seed{s}.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_physionet import VARS
from model import PilotModel
from train_pilot import train
from run_uq_baselines import make_data, CFG
from run_crps import gauss_crps, fit_scale
from run_stdfill import posthoc
from run_betanll import BetaNLLModel


@torch.no_grad()
def mu_y_sigma(model, dl, device, sigma="free"):
    """-> (mu, y, sigma) over all masked queries.
    sigma='free'  : the operator's sigma_hat (needs calibration; not output units)
    sigma='head'  : the trained head's own sigma (output units)
    sigma='none'  : mu/y only
    """
    model.eval()
    if hasattr(model.dec, "mode"):
        model.dec.mode = "mean"
    MU, Y, S = [], [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, aux, sig = model(batch)
        m = batch["q_mask"]
        MU.append(mu[m].cpu().numpy()); Y.append(batch["q_val"][m].cpu().numpy())
        if sigma == "free":
            S.append(sig["sigma"][m].cpu().numpy())
        elif sigma == "head":
            S.append(torch.exp(0.5 * aux)[m].cpu().numpy())
    out = (np.concatenate(MU), np.concatenate(Y))
    return out + ((np.concatenate(S),) if S else (None,))


@torch.no_grad()
def posthoc_sigma_on(model, head, dl, device):
    model.eval(); head.eval()
    S = []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        model(batch)
        s = (0.5 * head(model.last_features).squeeze(-1).clamp(-8, 6)).exp()
        S.append(s[batch["q_mask"]].cpu().numpy())
    return np.concatenate(S)


def fit_posthoc(model, tr, device, bs, epochs=20, lr=1e-3):
    """Same recipe as run_stdfill.posthoc, but returns the head so we can also
    evaluate it on validation (needed for the calibration fit)."""
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        tr.set_epoch(ep)
        for batch in DataLoader(tr, batch_size=bs, shuffle=True):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                mu, _, _ = model(batch)
                feat = model.last_features
            logv = head(feat).squeeze(-1).clamp(-8, 6)
            m = batch["q_mask"]
            nll = 0.5 * (logv + (mu - batch["q_val"]) ** 2 / logv.exp())
            loss = (nll * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    for p in model.parameters():
        p.requires_grad_(True)
    return head


def score(name, mu_v, y_v, s_v, mu_t, y_t, s_t, raw_ok):
    """CRPS raw (if sigma is in output units) and val-calibrated. Never fits on test."""
    a, b = fit_scale(s_v, mu_v, y_v)
    r = {"mae": float(np.abs(mu_t - y_t).mean()),
         "crps_cal": float(gauss_crps(mu_t, a * s_t + b, y_t).mean()),
         "scale_fit": [a, b]}
    if raw_ok:
        r["crps_raw"] = float(gauss_crps(mu_t, s_t, y_t).mean())
    print(f"  {name:28s} MAE {r['mae']:.4f}  CRPS cal {r['crps_cal']:.4f}"
          + (f"  raw {r['crps_raw']:.4f}" if raw_ok else ""), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ens", type=int, default=5)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tr, va, te, te_dl = make_data(args.seed, args.bs)
    va_dl = DataLoader(va, batch_size=args.bs)
    R = {"seed": args.seed, "protocol": "physionet interp, 30% masking",
         "epochs": args.epochs, "device": device}
    t0 = time.time()

    # ---- 1. base point model: our free signal, val-calibrated (the reference) ----
    print(f"[seed {args.seed}] base point model", flush=True)
    base = PilotModel(len(VARS), **CFG).to(device)
    train(base, tr, va, args.epochs, args.bs, args.lr, device, f"base{args.seed}")
    mu_v, y_v, sf_v = mu_y_sigma(base, va_dl, device, "free")
    mu_t, y_t, sf_t = mu_y_sigma(base, te_dl, device, "free")
    R["ours_sigmahat"] = score("ours: sigma_hat (free)", mu_v, y_v, sf_v,
                               mu_t, y_t, sf_t, raw_ok=False)
    R["base_mae"] = R["ours_sigmahat"]["mae"]

    # ---- 2. post-hoc variance head on frozen features (dMAE = 0) ----
    print("  post-hoc head on frozen features", flush=True)
    ph = fit_posthoc(base, tr, device, args.bs)
    R["posthoc_head"] = score("post-hoc var head", mu_v, y_v,
                              posthoc_sigma_on(base, ph, va_dl, device),
                              mu_t, y_t, posthoc_sigma_on(base, ph, te_dl, device),
                              raw_ok=True)

    # ---- 3. Gaussian-NLL head (own mu) ----
    print("  gaussian-NLL head", flush=True)
    nllm = PilotModel(len(VARS), **{**CFG, "head_mode": "nll"}).to(device)
    train(nllm, tr, va, args.epochs, args.bs, args.lr, device, f"nll{args.seed}")
    a_v, b_v, c_v = mu_y_sigma(nllm, va_dl, device, "head")
    a_t, b_t, c_t = mu_y_sigma(nllm, te_dl, device, "head")
    R["gaussian_nll_head"] = score("gaussian-NLL head", a_v, b_v, c_v, a_t, b_t, c_t, True)

    # ---- 4. beta-NLL head ----
    print("  beta-NLL head", flush=True)
    bn = BetaNLLModel(len(VARS), **{**CFG, "head_mode": "nll"}).to(device)
    train(bn, tr, va, args.epochs, args.bs, args.lr, device, f"bnll{args.seed}")
    a_v, b_v, c_v = mu_y_sigma(bn, va_dl, device, "head")
    a_t, b_t, c_t = mu_y_sigma(bn, te_dl, device, "head")
    R["beta_nll_head"] = score("beta-NLL head", a_v, b_v, c_v, a_t, b_t, c_t, True)

    # ---- 5. deep ensemble: mu = mean, sigma = std across members ----
    print(f"  deep ensemble ({args.ens} trainings)", flush=True)
    PV, PT = [], []
    for j in range(args.ens):
        torch.manual_seed(100 + j); np.random.seed(100 + j)
        mj = PilotModel(len(VARS), **CFG).to(device)
        train(mj, tr, va, args.epochs, args.bs, args.lr, device, f"ens{args.seed}_{j}")
        pv, y_v2, _ = mu_y_sigma(mj, va_dl, device, "none")
        pt, y_t2, _ = mu_y_sigma(mj, te_dl, device, "none")
        PV.append(pv); PT.append(pt)
    PV, PT = np.stack(PV), np.stack(PT)
    R["deep_ensemble"] = score("deep ensemble (5x)", PV.mean(0), y_v2, PV.std(0),
                               PT.mean(0), y_t2, PT.std(0), raw_ok=True)

    R["minutes"] = (time.time() - t0) / 60
    fn = f"results_crpsfull_seed{args.seed}.json"
    with open(fn, "w") as f:
        json.dump(R, f, indent=2)
    print(f"CRPSFULL_SEED{args.seed}_DONE ({R['minutes']:.1f} min) -> {fn}", flush=True)


if __name__ == "__main__":
    main()
