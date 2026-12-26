"""Last-layer Laplace baseline (Laplace Redux style) on the stdfill protocol.

Per seed s in {0..4}: retrain the base point model with the exact stdfill
recipe (same seeds -> same model), then fit a last-layer Laplace posterior:

  phi(x)  = pre_head output (dim 128) + bias term  -> 129-dim features
  GGN     = (1/s2) sum_train phi phi^T + tau_prior I   (s2 = train residual var)
  f-var   = phi^T GGN^{-1} phi ;  predictive var = s2 + f-var

tau_prior is grid-tuned on the validation split by Gaussian NLL.
Signal for ranking = predictive std per query, evaluated on the same test
stream as every other row of tab:unc_interp.

Output: results_laplace_seed{s}.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import VARS
from model import PilotModel
from train_pilot import train, collect
from eval_uncertainty import evaluate_signals
from run_uq_baselines import make_data, CFG


@torch.no_grad()
def phis_and_targets(model, ds_or_dl, device, bs=64, is_dl=False):
    model.eval()
    dl = ds_or_dl if is_dl else DataLoader(ds_or_dl, batch_size=bs, shuffle=False,
                                           num_workers=2)
    P, Y, MU = [], [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, _, _ = model(batch)
        m = batch["q_mask"]
        feat = model.last_features            # (B, M, d) pre_head output
        P.append(feat[m].cpu().numpy())
        Y.append(batch["q_val"][m].cpu().numpy())
        MU.append(mu[m].cpu().numpy())
    P = np.concatenate(P); ones = np.ones((len(P), 1), P.dtype)
    return np.concatenate([P, ones], 1), np.concatenate(Y), np.concatenate(MU)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr, va, te, te_dl = make_data(args.seed, args.bs)
    t0 = time.time()

    base = PilotModel(len(VARS), **CFG).to(device)
    train(base, tr, va, args.epochs, args.bs, args.lr, device, f"lap{args.seed}")
    err, sig = collect(base, te_dl, device)

    # features over train / val / test
    tr.set_epoch(0)
    Ptr, Ytr, MUtr = phis_and_targets(base, tr, device, args.bs)
    Pva, Yva, MUva = phis_and_targets(base, va, device, args.bs)
    Pte, _, _ = phis_and_targets(base, te_dl, device, is_dl=True)

    res = Ytr - MUtr
    s2 = float(np.maximum(res.var(), 1e-6))
    G = (Ptr.T @ Ptr) / s2                      # GGN, (129,129)

    best = (None, np.inf, None)
    for tau in np.logspace(-3, 4, 15):
        L = np.linalg.cholesky(G + tau * np.eye(G.shape[0]))
        W = np.linalg.solve(L, Pva.T)           # (129, Nva)
        fvar = (W ** 2).sum(0)
        pvar = s2 + fvar
        nll = float(0.5 * (np.log(2 * np.pi * pvar)
                           + (Yva - MUva) ** 2 / pvar).mean())
        if nll < best[1]:
            best = (float(tau), nll, L)
    tau, val_nll, L = best
    W = np.linalg.solve(L, Pte.T)
    lap_sig = np.sqrt(s2 + (W ** 2).sum(0))

    ev = evaluate_signals({"laplace": lap_sig}, err)["laplace"]
    R = {"seed": args.seed, "base_test_mae": float(err.mean()),
         "tau_prior": tau, "s2": s2, "val_nll": val_nll,
         "spearman": ev["spearman"], "ause": ev["ause"],
         "minutes": (time.time() - t0) / 60}
    with open(f"results_laplace_seed{args.seed}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"LAPLACE_SEED{args.seed}_DONE rho {ev['spearman']:.3f} "
          f"ause {ev['ause']:.3f} ({R['minutes']:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
