"""Interface-at-scale sweep: does the free-signal quality survive model growth?

Six backbones from ~0.4M to ~25M parameters, same data, same recipe
(PhysioNet interpolation, frac 0.3, seed 0).  Per config:
  test MAE, Spearman rho and AUSE for sigma_hat and trSigmaV,
  PICP@80 of the val-calibrated Gaussian, params, minutes.
Expected and honest: accuracy has a small-data sweet spot; the question the
sweep answers is whether the SIGNALS stay valid across the whole range, as
the size-independent identity predicts.

Output: results_scale.json
"""
from __future__ import annotations
import json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from train_pilot import train
from run_crps import predict_all, fit_scale
from eval_uncertainty import evaluate_signals

BASE = dict(variant="levy", eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
CONFIGS = [
    ("d64L3",  dict(dim=64,  enc_layers=3, heads=4)),
    ("d128L3", dict(dim=128, enc_layers=3, heads=4)),   # paper default
    ("d256L3", dict(dim=256, enc_layers=3, heads=8)),
    ("d256L6", dict(dim=256, enc_layers=6, heads=8)),
    ("d512L3", dict(dim=512, enc_layers=3, heads=8)),
    ("d512L6", dict(dim=512, enc_layers=6, heads=8)),
]
SEED, FRAC, EPOCHS, BS, LR = 0, 0.3, 60, 64, 3e-4


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits, mean, std = load_all(seed=SEED)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                seed=SEED, resample_each_epoch=res)
    tr, va, te = mk(splits["train"], True), mk(splits["val"], False), mk(splits["test"], False)
    va_dl, te_dl = DataLoader(va, batch_size=BS), DataLoader(te, batch_size=BS)

    R = {}
    for tag, cfg in CONFIGS:
        torch.manual_seed(SEED); np.random.seed(SEED)
        t0 = time.time()
        model = PilotModel(len(VARS), **BASE, **cfg).to(device)
        n_par = sum(p.numel() for p in model.parameters())
        train(model, tr, va, EPOCHS, BS, LR, device, tag)
        mu_v, y_v, sig_v = predict_all(model, va_dl, device)
        mu_t, y_t, sig_t = predict_all(model, te_dl, device)
        a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
        s_t = a * sig_t["sigma"] + b
        err = np.abs(mu_t - y_t)
        ev = evaluate_signals({"sigma": sig_t["sigma"],
                               "trSigmaV": sig_t["trSigmaV"]}, err)
        from scipy.stats import norm
        z80 = norm.ppf(0.9)
        R[tag] = {
            "params_M": n_par / 1e6,
            "mae": float(err.mean()),
            "rho_sigma": ev["sigma"]["spearman"],
            "ause_sigma": ev["sigma"]["ause"],
            "rho_trS": ev["trSigmaV"]["spearman"],
            "ause_trS": ev["trSigmaV"]["ause"],
            "picp80": float((err <= z80 * s_t).mean()),
            "scale_fit": [a, b],
            "minutes": (time.time() - t0) / 60,
        }
        print(f"[{tag}] {n_par/1e6:.1f}M  mae {R[tag]['mae']:.4f}  "
              f"rho_sig {R[tag]['rho_sigma']:.3f}  ause_trS {R[tag]['ause_trS']:.3f}  "
              f"picp80 {R[tag]['picp80']:.3f}  ({R[tag]['minutes']:.1f} min)", flush=True)
        with open("results_scale.json", "w") as f:
            json.dump(R, f, indent=2)
    print("SCALE_DONE")


if __name__ == "__main__":
    main()
