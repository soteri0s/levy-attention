"""Deep-ensemble row for tab:cohort, fully measured.

Trains the 5-member levy point-head ensemble exactly as the baseline suite
did (member torch-seeds 100..104, data split seed 0), then on set-b:

  SCREENING: 5 mean-mode passes; per-query ensemble mean + std.
    - own-error convention (as in tab:unc_interp): per-patient MAE of the
      ENSEMBLE's averaged predictions, ranked by per-patient mean spread
    - transfer convention: the same spread ranking member-0's error stream
    wall-clock = the 5 passes.

  CONTINUUM: 5 mean-mode passes over the dense grid, wall-clock.

Output: results_cohort_ens.json (+ ensemble member checkpoints ens_s*.pt)
"""
from __future__ import annotations
import json, time
import numpy as np
import torch

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from train_pilot import train
from run_cohort import load_setb, analyse
from run_cohort_full import (CFG, SEED, FRAC, EPOCHS, BS, LR,
                             build_screen_packs, build_cont_packs, batches)

N_ENS = 5


def main():
    device = "cuda"
    print(torch.cuda.get_device_name(0), flush=True)
    splits, mean, std = load_all(seed=SEED)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                seed=SEED, resample_each_epoch=res)
    tr, va = mk(splits["train"], True), mk(splits["val"], False)

    models, t0 = [], time.time()
    for s in range(N_ENS):
        torch.manual_seed(100 + s); np.random.seed(100 + s)
        m = PilotModel(len(VARS), **CFG).to(device)
        train(m, tr, va, EPOCHS, BS, LR, device, f"ens{s}")
        torch.save(m.state_dict(), f"ens_s{s}.pt")
        m.eval(); m.dec.mode = "mean"
        models.append(m)
    train_min = (time.time() - t0) / 60
    print(f"5 trainings: {train_min:.1f} min", flush=True)

    recs = load_setb(mean, std)
    spacks = build_screen_packs(recs)

    # ---- screening: 5 passes, timed --------------------------------------
    torch.cuda.synchronize(); t0 = time.time()
    mae_own, mae_m0, trust = [], [], []
    with torch.no_grad():
        for batch in batches(spacks, 64, device):
            preds = torch.stack([m(batch)[0] for m in models])   # (5,B,m)
            qm = batch["q_mask"]
            ens_mu, spread = preds.mean(0), preds.std(0)
            for i in range(qm.shape[0]):
                q = qm[i]
                y = batch["q_val"][i][q]
                mae_own.append(float((ens_mu[i][q] - y).abs().mean()))
                mae_m0.append(float((preds[0][i][q] - y).abs().mean()))
                trust.append(float(spread[i][q].mean()))
    torch.cuda.synchronize()
    t_screen = time.time() - t0
    mae_own, mae_m0, trust = map(np.array, (mae_own, mae_m0, trust))
    own, _, _ = analyse(mae_own, trust)
    m0, _, _ = analyse(mae_m0, trust)
    print(f"screening 5-pass: {t_screen:.2f}s", flush=True)
    print("own-error:", json.dumps(own), flush=True)
    print("member0-error:", json.dumps(m0), flush=True)

    # ---- continuum: 5 passes, timed --------------------------------------
    cpacks = build_cont_packs(recs)
    torch.cuda.synchronize(); t0 = time.time()
    total = 0
    with torch.no_grad():
        for batch in batches(cpacks, 16, device):
            for m in models:
                m(batch)
            total += int(batch["q_mask"].sum())
    torch.cuda.synchronize()
    t_cont = time.time() - t0
    print(f"continuum 5-pass: {total} q in {t_cont:.1f}s", flush=True)

    out = {"gpu": torch.cuda.get_device_name(0), "train_minutes": train_min,
           "screen_seconds": t_screen, "continuum_seconds": t_cont,
           "continuum_queries": total,
           "own_error": own, "member0_error": m0}
    with open("results_cohort_ens.json", "w") as f:
        json.dump(out, f, indent=2)
    print("COHORT_ENS_DONE")


if __name__ == "__main__":
    main()
