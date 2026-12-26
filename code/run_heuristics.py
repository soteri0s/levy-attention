"""Trivial free-signal baselines vs ours (the density objection, answered).

A referee can ask whether Lambda_q is anything more than local data density.
This run compares, on the same trained model and the same test stream:
  ours:        sigma_hat, trSigmaV, 1/Lambda
  heuristics:  dt_same    time gap to nearest SAME-variable context observation
               dt_any     time gap to nearest context observation of any variable
               cnt_same   count of same-variable context observations (negated)
               dens_win   same-variable observations within +-eps window (negated)
All are per-query, all free.  Metrics: Spearman rho and AUSE via the paper's
eval_uncertainty machinery.  Reuses wow_base.pt; GPU or CPU.
Output: results_heuristics.json
"""
from __future__ import annotations
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from eval_uncertainty import evaluate_signals, format_table

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
SEED, FRAC, BS, EPS_WIN = 0, 0.3, 64, 1.0 / 16.0


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED); np.random.seed(SEED)
    splits, mean, std = load_all(seed=SEED)
    te = InterpolationDataset(splits["test"], mean, std, target_frac=FRAC,
                              seed=SEED, resample_each_epoch=False)
    te_dl = DataLoader(te, batch_size=BS)

    model = PilotModel(len(VARS), **CFG).to(device)
    model.load_state_dict(torch.load("wow_base.pt", map_location=device))
    model.eval(); model.dec.mode = "mean"

    errs = []
    ours = {"sigma_hat": [], "trSigmaV": [], "1/Lambda": []}
    heur = {"dt_same": [], "dt_any": [], "cnt_same_neg": [], "dens_win_neg": []}
    with torch.no_grad():
        for batch in te_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            mu, _, sig = model(batch)
            qm = batch["q_mask"]
            errs.append((mu - batch["q_val"]).abs()[qm].cpu().numpy())
            ours["sigma_hat"].append(sig["sigma"][qm].cpu().numpy())
            ours["trSigmaV"].append(sig["trSigmaV"][qm].cpu().numpy())
            ours["1/Lambda"].append(sig["U"][qm].cpu().numpy())

            # heuristics from the raw batch (vectorised per sample)
            ot = batch["obs_time"].cpu().numpy(); ov = batch["obs_var"].cpu().numpy()
            om = batch["obs_mask"].cpu().numpy().astype(bool)
            qt = batch["q_time"].cpu().numpy(); qv = batch["q_var"].cpu().numpy()
            qmk = qm.cpu().numpy().astype(bool)
            B = ot.shape[0]
            for i in range(B):
                o_t, o_v = ot[i][om[i]], ov[i][om[i]]
                for j in np.where(qmk[i])[0]:
                    t, v = qt[i, j], qv[i, j]
                    same = o_t[o_v == v]
                    d_same = np.abs(same - t).min() if len(same) else 1.0
                    d_any = np.abs(o_t - t).min() if len(o_t) else 1.0
                    heur["dt_same"].append(d_same)
                    heur["dt_any"].append(d_any)
                    heur["cnt_same_neg"].append(-float(len(same)))
                    heur["dens_win_neg"].append(-float((np.abs(same - t) <= EPS_WIN).sum()))
    err = np.concatenate(errs)
    sigs = {k: np.concatenate(v) for k, v in ours.items()}
    sigs.update({k: np.asarray(v) for k, v in heur.items()})
    assert all(len(v) == len(err) for v in sigs.values())
    ev = evaluate_signals(sigs, err)
    print(format_table(ev), flush=True)
    with open("results_heuristics.json", "w") as f:
        json.dump(ev, f, indent=2)
    print("HEURISTICS_DONE")


if __name__ == "__main__":
    main()
