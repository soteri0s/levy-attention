"""Final experiment bundle (items 1-3 of the closing plan):

  sens   E6 remainder: grid (Lt x Lv) and tau sensitivity around the winning
         config, PhysioNet interpolation, levy only. MAE + AUSE per config.
  e5     E5 remainder: PICP@{80,90,95} of the val-calibrated Gaussian, and
         CRPS as a function of K (K-draw ensemble, K in {1,2,4,8,16,50}).
  crps5  tab:crps robustness: CRPS study at 10%/50% masking for seeds 0-4
         (seed 0 already exists; run 1-4).

Output: results_final_suite.json.  ~70 min on a 4090.
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from eval_uncertainty import evaluate_signals
from train_pilot import train
from run_crps import (gauss_crps, empirical_crps_exact, predict_all,
                      sample_K, fit_scale)

BASE = dict(dim=128, enc_layers=3, heads=4, variant="levy",
            eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)


def make_data(seed, bs, frac):
    splits, mean, std = load_all(seed=seed)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=frac,
                                                seed=seed, resample_each_epoch=res)
    tr = mk(splits["train"], True); va = mk(splits["val"], False); te = mk(splits["test"], False)
    return tr, va, DataLoader(va, batch_size=bs), DataLoader(te, batch_size=bs)


def run_one(cfg, seed, epochs, bs, lr, device, tag, frac=0.3):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, va_dl, te_dl = make_data(seed, bs, frac)
    model = PilotModel(len(VARS), **cfg).to(device)
    train(model, tr, va, epochs, bs, lr, device, tag)
    return model, va_dl, te_dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R = {"config": vars(args)}
    t0 = time.time()

    # ---------- (1) sensitivity sweeps ----------
    R["sens"] = {}
    grids = [("8x4", 1/8, 1/4), ("16x8", 1/16, 1/8), ("32x8", 1/32, 1/8), ("16x16", 1/16, 1/16)]
    for name, eps, eps_v in grids:
        cfg = {**BASE, "eps": eps, "eps_v": eps_v}
        m, _, te_dl = run_one(cfg, 0, args.epochs, args.bs, args.lr, device, f"grid{name}")
        mu, y, sig = predict_all(m, te_dl, device)
        err = np.abs(mu - y)
        ev = evaluate_signals({"sigma": sig["sigma"], "trSigmaV": sig["trSigmaV"]}, err)
        R["sens"][f"grid_{name}"] = {"mae": float(err.mean()),
                                     "ause_sigma": ev["sigma"]["ause"],
                                     "ause_trS": ev["trSigmaV"]["ause"]}
        print(f"[grid {name}] mae {err.mean():.4f} ause(sig) {ev['sigma']['ause']:.3f}", flush=True)
    for tau in (0.1, 0.25, 1.0, 2.0):
        cfg = {**BASE, "tau": tau}
        m, _, te_dl = run_one(cfg, 0, args.epochs, args.bs, args.lr, device, f"tau{tau}")
        mu, y, sig = predict_all(m, te_dl, device)
        err = np.abs(mu - y)
        ev = evaluate_signals({"sigma": sig["sigma"], "trSigmaV": sig["trSigmaV"]}, err)
        R["sens"][f"tau_{tau}"] = {"mae": float(err.mean()),
                                   "ause_sigma": ev["sigma"]["ause"],
                                   "ause_trS": ev["trSigmaV"]["ause"]}
        print(f"[tau {tau}] mae {err.mean():.4f} ause(sig) {ev['sigma']['ause']:.3f}", flush=True)

    # ---------- (2) E5: PICP + K-sweep at default config, frac .3, seed 0 ----------
    m, va_dl, te_dl = run_one(BASE, 0, args.epochs, args.bs, args.lr, device, "e5base")
    mu_v, y_v, sig_v = predict_all(m, va_dl, device)
    mu_t, y_t, sig_t = predict_all(m, te_dl, device)
    a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
    s_t = a * sig_t["sigma"] + b
    from scipy.stats import norm
    picp = {}
    for lvl in (0.80, 0.90, 0.95):
        zq = norm.ppf(0.5 + lvl / 2)
        inside = (np.abs(y_t - mu_t) <= zq * s_t).mean()
        picp[f"picp_{int(lvl*100)}"] = float(inside)
    R["e5_picp"] = {**picp, "scale_fit": [a, b]}
    print("PICP:", picp, flush=True)
    S50 = sample_K(m, te_dl, device, 50)
    ksweep = {}
    for K in (1, 2, 4, 8, 16, 50):
        ksweep[str(K)] = float(empirical_crps_exact(S50[:K], y_t).mean()) if K > 1 \
            else float(np.abs(S50[0] - y_t).mean())
    R["e5_ksweep"] = ksweep
    print("K-sweep CRPS:", ksweep, flush=True)

    # ---------- (3) CRPS seeds 1-4 at 10% / 50% ----------
    R["crps_seeds"] = {}
    for seed in (1, 2, 3, 4):
        for frac in (0.1, 0.5):
            tag = f"s{seed}f{int(frac*100)}"
            m, va_dl, te_dl = run_one(BASE, seed, args.epochs, args.bs, args.lr,
                                      device, tag, frac=frac)
            mu_v, y_v, sig_v = predict_all(m, va_dl, device)
            mu_t, y_t, sig_t = predict_all(m, te_dl, device)
            a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
            S = sample_K(m, te_dl, device, 50)
            R["crps_seeds"][tag] = {
                "crps_point": float(np.abs(mu_t - y_t).mean()),
                "crps_k50": float(empirical_crps_exact(S, y_t).mean()),
                "crps_gauss_cal": float(gauss_crps(mu_t, a * sig_t["sigma"] + b, y_t).mean()),
            }
            print(f"[{tag}]", R["crps_seeds"][tag], flush=True)

    R["minutes"] = (time.time() - t0) / 60
    with open("results_final_suite.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"done ({R['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
