"""Re-run the sigma-hat vs sqrt(trSigmaV) scale comparison of the paper's Sec 5.5,
with BOTH the original absolute grid and a scale-free (median-normalised) grid.

Motivation: fit_scale() in run_crps.py searches a in linspace(0, 12, 49) -- an
ABSOLUTE step of 0.25 -- while sqrt(trSigmaV) is ~20x larger than sigma_hat, so
its optimum (a ~ 0.16) falls strictly between the first two grid points and the
search returns a = 0. That is a grid artifact, not a property of the signal.

Outputs, per seed and per signal:
  paper_grid : (a,b), test CRPS, band coefficient of variation, coverage
  free_grid  : same, with the signal normalised to unit median before fitting

Result file: results_refit_scalefree.json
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
from run_crps import predict_all, gauss_crps

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
FRAC, EPOCHS, BS, LR = 0.3, 60, 64, 3e-4
SEEDS = (0, 1, 2)

B_GRID = np.linspace(0.05, 1.5, 30)          # in units of |err|.std(), as in run_crps
A_PAPER = np.linspace(0.0, 12.0, 49)         # step 0.25, ABSOLUTE  (what the paper ran)
A_FREE = np.linspace(0.0, 12.0, 481)         # step 0.025, applied to a unit-median signal


def fit(sig_v, mu_v, y_v, a_grid, scale):
    """Grid-search (a,b) minimising validation Gaussian CRPS for s = a*(sig/scale)+b."""
    v = sig_v / scale
    base = float(np.abs(y_v - mu_v).std())
    best, bc = None, np.inf
    for a in a_grid:
        s = a * v
        for bb in B_GRID:
            b = float(bb) * base
            c = float(gauss_crps(mu_v, s + b, y_v).mean())
            if c < bc:
                best, bc = (float(a), b), c
    return best, bc


def score(sig_t, mu_t, y_t, ab, scale):
    a, b = ab
    s = a * (sig_t / scale) + b
    out = {"crps": float(gauss_crps(mu_t, s, y_t).mean()),
           "band_cv": float(np.std(s) / np.mean(s)),
           "band_median": float(np.median(s))}
    for al in (0.2, 0.1, 0.05):
        z = norm.ppf(1 - al / 2)
        out[f"cov{int((1-al)*100)}"] = float((np.abs(y_t - mu_t) <= z * s).mean())
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R = {"note": "paper_grid reproduces run_crps.fit_scale; free_grid normalises "
                 "each signal to unit median before the same search",
         "a_paper_step": 0.25, "a_free_step": 0.025, "seeds": {}}
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        splits, mean, std = load_all(seed=seed)
        mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                    seed=seed, resample_each_epoch=res)
        model = PilotModel(len(VARS), **CFG).to(device)
        train(model, mk(splits["train"], True), mk(splits["val"], False),
              EPOCHS, BS, LR, device, f"refit_s{seed}")
        va = DataLoader(mk(splits["val"], False), batch_size=BS)
        te = DataLoader(mk(splits["test"], False), batch_size=BS)
        mu_v, y_v, sv = predict_all(model, va, device)
        mu_t, y_t, st = predict_all(model, te, device)

        sig = {"sigma": (sv["sigma"], st["sigma"]),
               "sqrt_trSigmaV": (np.sqrt(np.maximum(sv["trSigmaV"], 0.0)),
                                 np.sqrt(np.maximum(st["trSigmaV"], 0.0)))}
        entry = {"minutes": (time.time() - t0) / 60,
                 "n_val": int(len(y_v)), "n_test": int(len(y_t)),
                 "base_mae": float(np.abs(y_t - mu_t).mean())}
        for name, (v, t) in sig.items():
            med = float(np.median(v))
            e = {"median_val_signal": med}
            for tag, agrid, scale in (("paper_grid", A_PAPER, 1.0),
                                      ("free_grid", A_FREE, med)):
                ab, cval = fit(v, mu_v, y_v, agrid, scale)
                e[tag] = {"a": ab[0], "b": ab[1], "crps_val": cval,
                          **score(t, mu_t, y_t, ab, scale)}
            entry[name] = e
            print(f"[seed {seed}] {name}: paper a={e['paper_grid']['a']:.4f} "
                  f"crps={e['paper_grid']['crps']:.4f} cv={e['paper_grid']['band_cv']:.3f} | "
                  f"free a={e['free_grid']['a']:.4f} crps={e['free_grid']['crps']:.4f} "
                  f"cv={e['free_grid']['band_cv']:.3f}", flush=True)
        R["seeds"][str(seed)] = entry
        with open("results_refit_scalefree.json", "w") as f:
            json.dump(R, f, indent=2)
    print("REFIT_DONE", flush=True)


if __name__ == "__main__":
    main()
