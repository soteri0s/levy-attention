"""Multi-seed cohort screening: retrain the wow recipe at a given seed and screen
set-b with the same protocol as run_cohort_full (trust = per-patient mean signal;
MC dropout = 20 train-mode passes). Quality only, no timing.

Per seed: rho_patient for trSigmaV, sigma_hat, 1/Lambda, MC dropout, on the same
per-patient error stream. Output: results_cohort_ms_seed{s}.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from train_pilot import train
from run_cohort import load_setb, pack, N_MAX
from run_cohort_full import build_screen_packs, batches
from scipy.stats import spearmanr

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
FRAC, EPOCHS, BS, LR = 0.3, 60, 64, 3e-4
MC_PASSES = 20


@torch.no_grad()
def screen_signals(model, packs, device, bs=64):
    model.eval(); model.dec.mode = "mean"
    maes, tr_t, sg_t, ev_t = [], [], [], []
    for batch in batches(packs, bs, device):
        mu, _, sig = model(batch)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            m = qm[i]
            maes.append(float((mu[i][m] - batch["q_val"][i][m]).abs().mean()))
            tr_t.append(float(sig["trSigmaV"][i][m].mean()))
            sg_t.append(float(sig["sigma"][i][m].mean()))
            ev_t.append(float(sig["U"][i][m].mean()))
    return (np.array(maes), np.array(tr_t), np.array(sg_t), np.array(ev_t))


@torch.no_grad()
def screen_mc(model, packs, device, bs=64):
    model.dec.mode = "mean"
    trusts = []
    for batch in batches(packs, bs, device):
        model.train()
        preds = torch.stack([model(batch)[0] for _ in range(MC_PASSES)])
        model.eval()
        spread = preds.std(0)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            trusts.append(float(spread[i][qm[i]].mean()))
    return np.array(trusts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t0 = time.time()

    splits, mean, std = load_all(seed=args.seed)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                seed=args.seed, resample_each_epoch=res)
    model = PilotModel(len(VARS), **CFG).to(device)
    train(model, mk(splits["train"], True), mk(splits["val"], False),
          EPOCHS, BS, LR, device, f"cms{args.seed}")

    recs = load_setb(mean, std)
    packs = build_screen_packs(recs, seed=0)      # same targets across seeds
    maes, tr_t, sg_t, ev_t = screen_signals(model, packs, device)
    mc_t = screen_mc(model, packs, device)

    rho = lambda t: float(spearmanr(t, maes)[0])
    R = {"seed": args.seed, "n_patients": len(maes),
         "cohort_mean_mae": float(maes.mean()),
         "rho_trSigmaV": rho(tr_t), "rho_sigma": rho(sg_t),
         "rho_evidence": rho(ev_t), "rho_mc": rho(mc_t),
         "gap_tr_minus_mc": rho(tr_t) - rho(mc_t),
         "minutes": (time.time() - t0) / 60}
    with open(f"results_cohort_ms_seed{args.seed}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"COHORTMS_SEED{args.seed}_DONE trSV {R['rho_trSigmaV']:.3f} "
          f"mc {R['rho_mc']:.3f} gap {R['gap_tr_minus_mc']:+.3f} "
          f"({R['minutes']:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
