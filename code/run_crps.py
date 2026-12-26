"""CRPS study + per-query array dump (the two remaining E2 deliverables).

For masking fractions matching CSDI's published rows (10%, 50%) plus our
default (30%), train the base levy model and evaluate three predictive modes:

  point       deterministic mean only               (CRPS = MAE identity)
  k50         empirical CRPS from K=50 sampled outputs (the K-draw mode;
              matches CSDI's 50-sample budget)
  gauss-cal   Gaussian predictive N(mu, s^2) with s = a*sighat + b fitted on
              the VALIDATION set by minimising Gaussian CRPS; the free signal
              supplies the distribution scale, calibrated post-hoc.

Also dumps per-query arrays at the 30% setting for the risk-coverage figure:
err, sigma, trSigmaV, U, mc_dropout(20).

Output: results_crps.json + arrays_frac030.npz.  ~15 min on a 4090.
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from train_pilot import train, collect

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
SQRT_PI = float(np.sqrt(np.pi))


def gauss_crps(mu, s, y):
    """Closed-form CRPS of N(mu, s^2) against y (numpy arrays)."""
    from scipy.stats import norm
    s = np.maximum(s, 1e-6)
    z = (y - mu) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / SQRT_PI)


def empirical_crps_exact(samples, y):
    """CRPS via the sorted-sample identity: E|X-X'| = (2/K^2) * sum_i (2i-K-1) x_(i)."""
    K = samples.shape[0]
    term1 = np.abs(samples - y[None]).mean(0)
    ss = np.sort(samples, axis=0)
    coef = (2 * np.arange(1, K + 1) - K - 1)[:, None]
    exx = (coef * ss).sum(0) * 2.0 / (K * K)
    return term1 - 0.5 * exx


@torch.no_grad()
def predict_all(model, dl, device):
    model.eval()
    if hasattr(model.dec, "mode"):
        model.dec.mode = "mean"
    mus, ys, sig = [], [], {}
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, _, s = model(batch)
        m = batch["q_mask"]
        mus.append(mu[m].cpu().numpy()); ys.append(batch["q_val"][m].cpu().numpy())
        for k, v in s.items():
            sig.setdefault(k, []).append(v[m].cpu().numpy())
    return (np.concatenate(mus), np.concatenate(ys),
            {k: np.concatenate(v) for k, v in sig.items()})


@torch.no_grad()
def sample_K(model, dl, device, K):
    model.eval()
    model.dec.mode = "poisson"
    out = []
    for _ in range(K):
        preds = []
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            mu, _, _ = model(batch)
            preds.append(mu[batch["q_mask"]].cpu().numpy())
        out.append(np.concatenate(preds))
    model.dec.mode = "mean"
    return np.stack(out)                                        # (K, N)


def fit_scale(sig_val, mu_val, y_val):
    """Fit s = a*sigma + b minimising Gaussian CRPS on validation (coarse grid + refine)."""
    err = np.abs(y_val - mu_val)
    best = (None, np.inf)
    base = err.std()
    for a in np.linspace(0.0, 12.0, 49):
        for b in np.linspace(0.05, 1.5, 30) * base:
            c = gauss_crps(mu_val, a * sig_val + b, y_val).mean()
            if c < best[1]:
                best = ((float(a), float(b)), c)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.1, 0.3, 0.5])
    ap.add_argument("--K", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    splits, mean, std = load_all(seed=args.seed)
    results = {"config": vars(args)}
    t0 = time.time()

    for frac in args.fracs:
        tag = f"frac{int(frac*100):03d}"
        mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=frac,
                                                    seed=args.seed, resample_each_epoch=res)
        tr, va, te = mk(splits["train"], True), mk(splits["val"], False), mk(splits["test"], False)
        va_dl, te_dl = DataLoader(va, batch_size=args.bs), DataLoader(te, batch_size=args.bs)

        model = PilotModel(len(VARS), **CFG).to(device)
        train(model, tr, va, args.epochs, args.bs, args.lr, device, tag)

        mu_v, y_v, sig_v = predict_all(model, va_dl, device)
        mu_t, y_t, sig_t = predict_all(model, te_dl, device)
        a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
        s_t = a * sig_t["sigma"] + b

        S = sample_K(model, te_dl, device, args.K)
        r = {
            "mae": float(np.abs(mu_t - y_t).mean()),
            "crps_point": float(np.abs(mu_t - y_t).mean()),
            "crps_k50": float(empirical_crps_exact(S, y_t).mean()),
            "crps_gauss_cal": float(gauss_crps(mu_t, s_t, y_t).mean()),
            "scale_fit": [a, b],
            "n_queries": int(len(y_t)),
        }
        results[tag] = r
        print(f"[{tag}] MAE {r['mae']:.4f} | CRPS point {r['crps_point']:.4f} "
              f"| k50 {r['crps_k50']:.4f} | gauss-cal {r['crps_gauss_cal']:.4f}", flush=True)

        if abs(frac - 0.3) < 1e-6:
            err_arrays, sigs = collect(model, te_dl, device)   # incl. mc_dropout, k_draw
            np.savez("arrays_frac030.npz",
                     err=err_arrays, sigma=sigs["sigma"], trSigmaV=sigs["trSigmaV"],
                     U=sigs["U"], mc_dropout=sigs["mc_dropout"],
                     k_draw=sigs["k_draw_spread"])
            print("arrays_frac030.npz saved", flush=True)

    results["minutes"] = (time.time() - t0) / 60
    with open("results_crps.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"done ({results['minutes']:.1f} min) -> results_crps.json")


if __name__ == "__main__":
    main()
