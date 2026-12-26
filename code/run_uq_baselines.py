"""The remaining E2 baselines (the paper's \\todo{P} suite), all same-backbone.

PhysioNet-2012 interpolation, winning config (chan_axis, eps 0.0625, eps_v 0.125).
Runs, sharing splits/eval with train_pilot.py:

  base       levy point-head model (the reference; also source of free signals
             sigma_hat / trSigmaV / 1/Lambda, MC-dropout(20), K-draw)
  ensemble   5 x levy point-head (seeds 100..104); signal = std of predictions
  nll        heteroscedastic Gaussian head (1 pass, post-decode)
  quantile   pinball (q10,q50,q90) head; signal = interval width (CQR-style)
  evidential Deep Evidential Regression NIG head
  ddu        DDU-style feature-density: GMM fit on train penultimate features
             of the BASE model; signal = -log density (no extra training)
  sampled    ablation arm: levy trained on the Poisson-sampled path (ST)

Output: results_uq_baselines.json + printed table.
Cost: ~40-60 min on one RTX 4090.
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from eval_uncertainty import evaluate_signals, format_table
from train_pilot import train, collect

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)


def make_data(seed, bs):
    splits, mean, std = load_all(seed=seed)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, seed=seed,
                                                resample_each_epoch=res)
    tr = mk(splits["train"], True); va = mk(splits["val"], False); te = mk(splits["test"], False)
    return tr, va, te, DataLoader(te, batch_size=bs)


@torch.no_grad()
def head_signal_and_err(model, dl, device):
    model.eval()
    sigs, errs = [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, _, _ = model(batch)
        m = batch["q_mask"]
        errs.append((mu - batch["q_val"]).abs()[m].cpu().numpy())
        sigs.append(model.head_uncertainty(batch)[m].cpu().numpy())
    return np.concatenate(errs), np.concatenate(sigs)


@torch.no_grad()
def preds_and_err(model, dl, device):
    model.eval()
    ps, es = [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, _, _ = model(batch)
        m = batch["q_mask"]
        ps.append(mu[m].cpu().numpy())
        es.append(batch["q_val"][m].cpu().numpy())
    return np.concatenate(ps), np.concatenate(es)


@torch.no_grad()
def ddu_signal(model, tr_ds, dl, device, bs, n_fit=200_000, n_comp=20, d_proj=32):
    """Fit a GMM on train-query penultimate features of the trained base model."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    model.eval()
    feats = []
    tr_dl = DataLoader(tr_ds, batch_size=bs)
    for batch in tr_dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        model(batch)
        m = batch["q_mask"]
        feats.append(model.last_features[m].cpu().numpy())
        if sum(f.shape[0] for f in feats) > n_fit:
            break
    F = np.concatenate(feats)[:n_fit]
    pca = PCA(n_components=d_proj).fit(F)
    gmm = GaussianMixture(n_components=n_comp, covariance_type="full",
                          reg_covar=1e-4, random_state=0).fit(pca.transform(F))
    out = []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        model(batch)
        m = batch["q_mask"]
        z = pca.transform(model.last_features[m].cpu().numpy())
        out.append(-gmm.score_samples(z))          # high = low density = uncertain
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ens", type=int, default=5)
    ap.add_argument("--out", default="results_uq_baselines.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tr, va, te, te_dl = make_data(args.seed, args.bs)
    t0 = time.time()
    results = {"config": {**CFG, **vars(args)}}
    signals, err_ref = {}, None

    # ---- base levy model: free signals + MC-dropout + K-draw ----------------
    base = PilotModel(len(VARS), **CFG).to(device)
    results["base_val"] = train(base, tr, va, args.epochs, args.bs, args.lr, device, "base")
    err, sig = collect(base, te_dl, device)
    err_ref = err
    results["base_test_mae"] = float(err.mean())
    signals["sigma_hat (free)"] = sig["sigma"]
    signals["trSigmaV (free)"] = sig["trSigmaV"]
    signals["1/Lambda (free)"] = sig["U"]
    signals["k_draw_spread (K=8)"] = sig["k_draw_spread"]
    signals["mc_dropout (20x)"] = sig["mc_dropout"]

    # ---- DDU-style density on the SAME base model ---------------------------
    signals["ddu_density (base)"] = ddu_signal(base, tr, te_dl, device, args.bs)

    # ---- deep ensemble ------------------------------------------------------
    preds = []
    for s in range(args.ens):
        torch.manual_seed(100 + s); np.random.seed(100 + s)
        m = PilotModel(len(VARS), **CFG).to(device)
        train(m, tr, va, args.epochs, args.bs, args.lr, device, f"ens{s}")
        p, y = preds_and_err(m, te_dl, device)
        preds.append(p)
    P = np.stack(preds)                      # (ens, N)
    ens_mean = P.mean(0)
    results["ensemble_test_mae"] = float(np.abs(ens_mean - y).mean())
    signals[f"deep_ensemble ({args.ens}x)"] = P.std(0)
    # NOTE: ensemble ranks against ITS OWN errors for its own AUSE; for the
    # shared table we rank its spread against the BASE model's errors is wrong.
    # We therefore evaluate ensemble separately below.

    # ---- trained heads ------------------------------------------------------
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    for mode, name in (("nll", "gaussian_nll head"), ("quantile", "quantile width"),
                       ("evidential", "evidential (DER)")):
        m = PilotModel(len(VARS), **{**CFG, "head_mode": mode}).to(device)
        train(m, tr, va, args.epochs, args.bs, args.lr, device, mode)
        e_h, s_h = head_signal_and_err(m, te_dl, device)
        results[f"{mode}_test_mae"] = float(e_h.mean())
        ev = evaluate_signals({name: s_h}, e_h)
        results[f"{mode}_signals"] = ev
        print(f"[{mode}] mae {e_h.mean():.4f}")
        print(format_table(ev))

    # ---- sampled-training ablation -----------------------------------------
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    samp = PilotModel(len(VARS), **{**CFG, "sample_train": True}).to(device)
    results["sampled_val"] = train(samp, tr, va, args.epochs, args.bs, args.lr,
                                   device, "sampled")
    e_s, _ = preds_and_err(samp, te_dl, device)
    # accuracy comparison only
    p_s, y_s = preds_and_err(samp, te_dl, device)
    results["sampled_test_mae"] = float(np.abs(p_s - y_s).mean())

    # ---- shared-error table (signals on the base model's error stream) ------
    ev_shared = evaluate_signals(
        {k: v for k, v in signals.items() if not k.startswith("deep_ensemble")}, err_ref)
    results["shared_signals"] = ev_shared
    # ensemble evaluated on its own error stream (same-model principle)
    ev_ens = evaluate_signals({f"deep_ensemble ({args.ens}x)":
                               signals[f"deep_ensemble ({args.ens}x)"]},
                              np.abs(ens_mean - y))
    results["ensemble_signals"] = ev_ens

    print("\n=== SAME-MODEL SIGNALS vs base-model |error| ===")
    print(format_table(ev_shared))
    print("\n=== DEEP ENSEMBLE (own predictions/errors) ===")
    print(format_table(ev_ens))
    print(f"\nMAE: base {results['base_test_mae']:.4f} | ens-mean {results['ensemble_test_mae']:.4f}"
          f" | sampled-train {results['sampled_test_mae']:.4f}"
          f" | nll {results['nll_test_mae']:.4f} | quant {results['quantile_test_mae']:.4f}"
          f" | evid {results['evidential_test_mae']:.4f}")
    results["minutes"] = (time.time() - t0) / 60
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"({results['minutes']:.1f} min) saved -> {args.out}")


if __name__ == "__main__":
    main()
