"""Cohort screening, full same-GPU study: ours vs MC dropout, quality AND cost.

Retrains wow_base (same recipe as demo_wow: d128L3, seed 0, frac 0.3, 60 ep,
bs 64, lr 3e-4) because the original checkpoint was lost with the pod, then
measures EVERYTHING on this one checkpoint and this one GPU:

  SCREENING (set-b, 70/30 split per record):
    - error stream: one eval-mode pass (per-patient MAE)  [shared by both]
    - ours: per-patient trust = mean calibrated sigma-hat, wall-clock of 1 pass
    - MC dropout: 20 train-mode passes, per-query spread = std over passes,
      per-patient trust = mean spread; wall-clock of the 20 passes
    - patient-level Spearman / top-half / flagged-decile for BOTH signals
      on the SAME error stream (affine calibration cannot change these ranks)

  CONTINUUM (dense 36x288 grid per record):
    - ours: 1 pass, measured
    - MC dropout: 20 passes, measured
    - K-draw K=50 at the layer (counts redrawn, kernel/field once), measured

Output: results_cohort_full.json + cohort_patients_full.npz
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
from run_cohort import load_setb, pack, analyse, N_MAX, GRID_T

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
SEED, FRAC, EPOCHS, BS, LR = 0, 0.3, 60, 64, 3e-4
MC_PASSES = 20


def build_screen_packs(recs, m_max=192, seed=0):
    rng = np.random.RandomState(seed)
    packs = []
    for t, v, x in recs:
        s = len(t)
        n_tgt = max(1, min(int(0.3 * s), m_max))
        tgt = np.zeros(s, bool)
        tgt[rng.choice(s, n_tgt, replace=False)] = True
        packs.append(pack((t[~tgt], v[~tgt], x[~tgt]),
                          (t[tgt], v[tgt], x[tgt]), N_MAX, m_max, "cpu"))
    return packs


def batches(packs, bs, device):
    for lo in range(0, len(packs), bs):
        yield {k: torch.stack([p[k] for p in packs[lo:lo + bs]]).to(device)
               for k in packs[0]}


@torch.no_grad()
def screen_ours(model, packs, a, b, device, bs=64):
    model.eval(); model.dec.mode = "mean"
    torch.cuda.synchronize()
    t0 = time.time()
    maes, trusts, nq = [], [], 0
    for batch in batches(packs, bs, device):
        mu, _, sig = model(batch)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            m = qm[i]
            maes.append(float((mu[i][m] - batch["q_val"][i][m]).abs().mean()))
            trusts.append(float((a * sig["sigma"][i][m] + b).mean()))
            nq += int(m.sum())
    torch.cuda.synchronize()
    return np.array(maes), np.array(trusts), nq, time.time() - t0


@torch.no_grad()
def screen_mc(model, packs, device, bs=64):
    model.dec.mode = "mean"
    torch.cuda.synchronize()
    t0 = time.time()
    trusts = []
    for batch in batches(packs, bs, device):
        model.train()                              # dropout ON
        preds = torch.stack([model(batch)[0] for _ in range(MC_PASSES)])
        model.eval()
        spread = preds.std(0)                      # (B, m)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            trusts.append(float(spread[i][qm[i]].mean()))
    torch.cuda.synchronize()
    return np.array(trusts), time.time() - t0


def build_cont_packs(recs):
    g = np.linspace(0, 1, GRID_T).astype(np.float32)
    qt = np.tile(g, len(VARS))
    qv = np.repeat(np.arange(len(VARS), dtype=np.int64), GRID_T)
    m = len(qt)
    return [pack((t, v, x), (qt, qv, np.zeros(m, np.float32)), N_MAX, m, "cpu")
            for t, v, x in recs]


@torch.no_grad()
def cont_time(model, packs, device, bs=16, mode="ours"):
    model.dec.mode = "mean"
    torch.cuda.synchronize()
    t0 = time.time()
    total = 0
    for batch in batches(packs, bs, device):
        if mode == "ours":
            model.eval()
            model(batch)
        elif mode == "mc":
            model.train()
            for _ in range(MC_PASSES):
                model(batch)
            model.eval()
        elif mode == "kdraw":
            # same code path as tab:cost's K-draw row (run_crps.sample_K):
            # full forward with Poisson-sampled decode, 50 times
            model.eval()
            model.dec.mode = "poisson"
            for _ in range(50):
                model(batch)
            model.dec.mode = "mean"
        total += int(batch["q_mask"].sum())
    torch.cuda.synchronize()
    return total, time.time() - t0


def main():
    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}", flush=True)
    torch.manual_seed(SEED); np.random.seed(SEED)

    splits, mean, std = load_all(seed=SEED)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                seed=SEED, resample_each_epoch=res)
    tr, va = mk(splits["train"], True), mk(splits["val"], False)

    model = PilotModel(len(VARS), **CFG).to(device)
    t0 = time.time()
    train(model, tr, va, EPOCHS, BS, LR, device, "wowbase2")
    train_min = (time.time() - t0) / 60
    torch.save(model.state_dict(), "wow_base2.pt")
    print(f"trained in {train_min:.1f} min", flush=True)

    mu_v, y_v, sig_v = predict_all(model, DataLoader(va, batch_size=BS), device)
    a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
    print(f"calibration a={a} b={b:.4f}", flush=True)

    recs = load_setb(mean, std)
    print(f"set-b records: {len(recs)}", flush=True)
    spacks = build_screen_packs(recs)

    maes, trust_s, nq, t_ours = screen_ours(model, spacks, a, b, device)
    stats_s, _, _ = analyse(maes, trust_s)
    print(f"ours screening: {t_ours:.2f}s  {json.dumps(stats_s)}", flush=True)

    trust_mc, t_mc = screen_mc(model, spacks, device)
    stats_mc, _, _ = analyse(maes, trust_mc)
    print(f"mc screening:   {t_mc:.2f}s  {json.dumps(stats_mc)}", flush=True)

    cpacks = build_cont_packs(recs)
    n1, tc_ours = cont_time(model, cpacks, device, mode="ours")
    print(f"continuum ours:  {n1} q in {tc_ours:.1f}s", flush=True)
    _, tc_mc = cont_time(model, cpacks, device, mode="mc")
    print(f"continuum mc:    {tc_mc:.1f}s", flush=True)
    _, tc_kd = cont_time(model, cpacks, device, mode="kdraw")
    print(f"continuum kdraw: {tc_kd:.1f}s", flush=True)

    out = {"gpu": gpu, "train_minutes": train_min, "n_records": len(recs),
           "screen_queries": nq,
           "ours": {**stats_s, "screen_seconds": t_ours},
           "mc_dropout": {**stats_mc, "screen_seconds": t_mc,
                          "passes": MC_PASSES},
           "continuum": {"queries": n1, "ours_seconds": tc_ours,
                         "mc_seconds": tc_mc, "kdraw50_seconds": tc_kd}}
    with open("results_cohort_full.json", "w") as f:
        json.dump(out, f, indent=2)
    np.savez("cohort_patients_full.npz", mae=maes, trust_sigma=trust_s,
             trust_mc=trust_mc)
    print("COHORT_FULL_DONE")


if __name__ == "__main__":
    main()
