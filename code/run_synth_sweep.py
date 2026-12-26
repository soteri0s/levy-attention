"""Coverage x conflict sweep: do the two factors answer to their own causes?

One model is trained on synthetic records where BOTH knobs vary fully, then
frozen. It is then evaluated on a grid of test sets in which the amplitude of
coverage variation and of conflict variation are dialled independently. Only
the test distribution changes across cells; the model and its weights do not.

Prediction (eq. 12): rho(1/Lambda) should grow along the coverage axis and stay
flat along the conflict axis; rho(tr Sigma_V) should do the reverse.

Output: results_synth_sweep.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import InterpolationDataset
from model import PilotModel
from train_pilot import train
from eval_uncertainty import evaluate_signals
from run_uq_baselines import CFG
import synth_data as SD


@torch.no_grad()
def free_signals(model, dl, device):
    """Only the three free signals + error: no MC dropout, no K-draw."""
    model.eval()
    errs, acc = [], {}
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, _, sig = model(batch)
        m = batch["q_mask"]
        errs.append((mu - batch["q_val"]).abs()[m].cpu().numpy())
        for k in ("sigma", "trSigmaV", "U"):
            acc.setdefault(k, []).append(sig[k][m].cpu().numpy())
    return (np.concatenate(errs),
            {k: np.concatenate(v) for k, v in acc.items()})


def make_ds(recs, mean, std, seed, resample=False):
    return InterpolationDataset(recs, mean, std, seed=seed,
                                resample_each_epoch=resample)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=120)
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--grid", type=float, nargs="+", default=[0.0, 0.33, 0.67, 1.0])
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t0 = time.time()

    # ---- train once, on records where BOTH knobs vary fully ----------------
    tr_recs, _ = SD.make_records(args.n_train, 1.0, 1.0, seed=1000 + args.seed)
    va_recs, _ = SD.make_records(args.n_val,   1.0, 1.0, seed=2000 + args.seed)
    mean, std = SD.train_stats(tr_recs)
    tr = make_ds(tr_recs, mean, std, args.seed, resample=True)
    va = make_ds(va_recs, mean, std, args.seed)

    model = PilotModel(SD.N_VARS, **CFG).to(device)
    train(model, tr, va, args.epochs, args.bs, args.lr, device, f"syn{args.seed}")
    train_min = (time.time() - t0) / 60

    # ---- evaluate the frozen model across the (a_cov, a_conf) grid ---------
    R = {"seed": args.seed, "grid": args.grid, "cells": [],
         "config": {"n_train": args.n_train, "n_test": args.n_test,
                    "epochs": args.epochs, "n_vars": SD.N_VARS,
                    "cov_depth": SD.COV_DEPTH, "conf_mult": SD.CONF_MULT,
                    "s_base": SD.S_BASE, "n_base": SD.N_BASE},
         "train_minutes": train_min}
    for a_cov in args.grid:
        for a_conf in args.grid:
            recs, lev = SD.make_records(args.n_test, a_cov, a_conf,
                                        seed=3000 + args.seed)
            dl = DataLoader(make_ds(recs, mean, std, args.seed), batch_size=args.bs)
            err, sig = free_signals(model, dl, device)
            ev = evaluate_signals({"1/Lambda": sig["U"], "trSigmaV": sig["trSigmaV"],
                                   "sigma_hat": sig["sigma"]}, err)
            R["cells"].append({
                "a_cov": a_cov, "a_conf": a_conf,
                "mae": float(err.mean()), "n_queries": int(err.size),
                "obs_spread": float(np.std([l["n_obs"] for l in lev])),
                "band_spread": float(np.std([l["band"] for l in lev])),
                **{k: {"spearman": v["spearman"], "ause": v["ause"]}
                   for k, v in ev.items() if not k.startswith("_")}})
            print(f"[a_cov={a_cov:.2f} a_conf={a_conf:.2f}] "
                  f"rho(1/L)={ev['1/Lambda']['spearman']:+.3f}  "
                  f"rho(trSV)={ev['trSigmaV']['spearman']:+.3f}  "
                  f"rho(sig)={ev['sigma_hat']['spearman']:+.3f}  mae={err.mean():.3f}",
                  flush=True)
    R["minutes"] = (time.time() - t0) / 60
    with open(f"results_synth_sweep_seed{args.seed}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"SYNTH_SWEEP_SEED{args.seed}_DONE ({R['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
