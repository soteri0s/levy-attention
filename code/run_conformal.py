"""Split-conformal intervals on top of sigma-hat (CPU job; reuses wow_base.pt).

Nonconformity R_i = |y_i - mu_i| / s_i with s = a*sighat + b (scale fitted on
validation by CRPS, as in the paper). The conformal quantile
q_alpha = the ceil((n+1)(1-alpha))/n empirical quantile of {R_i} on validation
gives intervals mu +- q_alpha * s with finite-sample marginal coverage >= 1-alpha
(split-conformal guarantee). Report empirical test coverage and median width
at alpha in {0.2, 0.1, 0.05}, next to the plain Gaussian z-intervals.

Output: results_conformal.json
"""
from __future__ import annotations
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from run_crps import predict_all, fit_scale

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
SEED, FRAC, BS = 0, 0.3, 64


def main():
    device = "cpu"                       # GPU is busy with the CSDI runs
    torch.manual_seed(SEED); np.random.seed(SEED)
    splits, mean, std = load_all(seed=SEED)
    mk = lambda recs: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                           seed=SEED, resample_each_epoch=False)
    va_dl = DataLoader(mk(splits["val"]), batch_size=BS)
    te_dl = DataLoader(mk(splits["test"]), batch_size=BS)

    model = PilotModel(len(VARS), **CFG)
    model.load_state_dict(torch.load("wow_base.pt", map_location="cpu"))
    model.eval()

    mu_v, y_v, sig_v = predict_all(model, va_dl, device)
    mu_t, y_t, sig_t = predict_all(model, te_dl, device)
    a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
    s_v = a * sig_v["sigma"] + b
    s_t = a * sig_t["sigma"] + b

    R = np.abs(y_v - mu_v) / s_v
    n = len(R)
    out = {"scale_fit": [a, b], "n_val": int(n), "n_test": int(len(y_t))}
    from scipy.stats import norm
    for alpha in (0.2, 0.1, 0.05):
        k = int(np.ceil((n + 1) * (1 - alpha)))
        q = np.sort(R)[min(k, n) - 1]
        cover = float((np.abs(y_t - mu_t) <= q * s_t).mean())
        width_c = float(np.median(2 * q * s_t))
        z = norm.ppf(1 - alpha / 2)
        cover_g = float((np.abs(y_t - mu_t) <= z * s_t).mean())
        width_g = float(np.median(2 * z * s_t))
        out[f"alpha_{alpha}"] = {"q_conformal": float(q),
                                 "coverage_conformal": cover, "width_conformal": width_c,
                                 "z_gauss": float(z),
                                 "coverage_gauss": cover_g, "width_gauss": width_g}
        print(f"alpha {alpha}: conformal cov {cover:.3f} (w {width_c:.2f}) "
              f"| gauss cov {cover_g:.3f} (w {width_g:.2f})", flush=True)
    with open("results_conformal.json", "w") as f:
        json.dump(out, f, indent=2)
    print("CONFORMAL_DONE")


if __name__ == "__main__":
    main()
