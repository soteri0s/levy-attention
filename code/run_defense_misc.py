"""Q6 + Q3 (interpolation): one seed-0 training of the tab:dist recipe, then
(a) calibrated-Gaussian CRPS + coverage with score = sigma_hat  (repro)
(b) the same with score = sqrt(trSigmaV)                        (Q6)
(c) per-query Lambda_q quantiles on the test stream             (Q3)

Output: results_defense_misc.json
"""
from __future__ import annotations
import json, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import norm

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from train_pilot import train
from run_crps import predict_all, fit_scale, gauss_crps

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
SEED, FRAC, EPOCHS, BS, LR = 0, 0.3, 60, 64, 3e-4


def cov_width(mu, s, y, alphas=(0.2, 0.1, 0.05)):
    out = {}
    for al in alphas:
        z = norm.ppf(1 - al / 2)
        lo, hi = mu - z * s, mu + z * s
        out[f"cov{int((1-al)*100)}"] = float(((y >= lo) & (y <= hi)).mean())
        out[f"width{int((1-al)*100)}"] = float(np.median(2 * z * s))
    return out


def main():
    device = "cuda"
    torch.manual_seed(SEED); np.random.seed(SEED)
    t0 = time.time()
    splits, mean, std = load_all(seed=SEED)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                seed=SEED, resample_each_epoch=res)
    model = PilotModel(len(VARS), **CFG).to(device)
    train(model, mk(splits["train"], True), mk(splits["val"], False),
          EPOCHS, BS, LR, device, "dmisc")
    va_dl = DataLoader(mk(splits["val"], False), batch_size=BS)
    te_dl = DataLoader(mk(splits["test"], False), batch_size=BS)
    mu_v, y_v, sig_v = predict_all(model, va_dl, device)
    mu_t, y_t, sig_t = predict_all(model, te_dl, device)

    R = {"minutes_train": (time.time() - t0) / 60}
    for name, sv, st in [("sigma", sig_v["sigma"], sig_t["sigma"]),
                         ("sqrt_trSigmaV", np.sqrt(np.maximum(sig_v["trSigmaV"], 0)),
                          np.sqrt(np.maximum(sig_t["trSigmaV"], 0)))]:
        a, b = fit_scale(sv, mu_v, y_v)
        s_t = a * st + b
        R[name] = {"scale": [a, b],
                   "crps": float(gauss_crps(mu_t, s_t, y_t).mean()),
                   **cov_width(mu_t, s_t, y_t)}
        print(f"[{name}] crps {R[name]['crps']:.4f} cov80 {R[name]['cov80']:.3f}",
              flush=True)

    lam = 1.0 / np.maximum(sig_t["U"], 1e-12)
    qs = {q: float(np.quantile(lam, q)) for q in (0.0, 0.01, 0.05, 0.5)}
    R["lambda_quantiles_interp_test"] = qs
    R["frac_lambda_lt_2"] = float((lam < 2.0).mean())
    print("Lambda quantiles:", {k: round(v, 1) for k, v in qs.items()},
          "frac<2:", R["frac_lambda_lt_2"], flush=True)

    with open("results_defense_misc.json", "w") as f:
        json.dump(R, f, indent=2)
    print("DEFENSEMISC_DONE", flush=True)


if __name__ == "__main__":
    main()
