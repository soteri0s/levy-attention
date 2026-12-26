"""Full 5-seed cohort protocol: per seed, train the wow recipe, screen set-b with
every quality signal of tab:cohort (trSigmaV, sigma, 1/Lambda, MC dropout,
5-member deep ensemble on its own predictions, post-hoc variance head), and save
per-patient arrays so every tab:cohort quality column can be recomputed as
mean+-std over seeds. No timing (wall-clocks stay with the reported checkpoint).

Output: results_cohort5_seed{s}.json + cohort5_seed{s}.npz
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from train_pilot import train
from run_cohort import load_setb, analyse
from run_cohort_full import build_screen_packs, batches
from scipy.stats import spearmanr

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
FRAC, EPOCHS, BS, LR = 0.3, 60, 64, 3e-4
MC_PASSES, ENS = 20, 5


@torch.no_grad()
def screen_base(model, packs, device, bs=64):
    model.eval(); model.dec.mode = "mean"
    maes, tr, sg, ev = [], [], [], []
    for batch in batches(packs, bs, device):
        mu, _, sig = model(batch)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            m = qm[i]
            maes.append(float((mu[i][m] - batch["q_val"][i][m]).abs().mean()))
            tr.append(float(sig["trSigmaV"][i][m].mean()))
            sg.append(float(sig["sigma"][i][m].mean()))
            ev.append(float(sig["U"][i][m].mean()))
    return map(np.array, (maes, tr, sg, ev))


@torch.no_grad()
def screen_mc(model, packs, device, bs=64):
    model.dec.mode = "mean"
    t = []
    for batch in batches(packs, bs, device):
        model.train()
        preds = torch.stack([model(batch)[0] for _ in range(MC_PASSES)])
        model.eval()
        spread = preds.std(0)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            t.append(float(spread[i][qm[i]].mean()))
    return np.array(t)


@torch.no_grad()
def screen_ens(models, packs, device, bs=64):
    for m in models:
        m.eval(); m.dec.mode = "mean"
    maes, t = [], []
    for batch in batches(packs, bs, device):
        preds = torch.stack([m(batch)[0] for m in models])
        mu = preds.mean(0); spread = preds.std(0)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            mm = qm[i]
            maes.append(float((mu[i][mm] - batch["q_val"][i][mm]).abs().mean()))
            t.append(float(spread[i][mm].mean()))
    return np.array(maes), np.array(t)


def train_posthoc(model, tr_ds, device, bs, epochs=20, lr=1e-3):
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        tr_ds.set_epoch(ep)
        for batch in DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=2):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                mu, _, _ = model(batch)
                feat = model.last_features
            logv = head(feat).squeeze(-1).clamp(-8, 6)
            m = batch["q_mask"]
            nll = 0.5 * (logv + (mu - batch["q_val"]) ** 2 / logv.exp())
            loss = (nll * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    return head


@torch.no_grad()
def screen_posthoc(model, head, packs, device, bs=64):
    model.eval(); model.dec.mode = "mean"
    t = []
    for batch in batches(packs, bs, device):
        model(batch)
        s = (0.5 * head(model.last_features).squeeze(-1).clamp(-8, 6)).exp()
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            t.append(float(s[i][qm[i]].mean()))
    return np.array(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda"
    t0 = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    splits, mean, std = load_all(seed=args.seed)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                seed=args.seed, resample_each_epoch=res)
    tr_ds, va_ds = mk(splits["train"], True), mk(splits["val"], False)
    base = PilotModel(len(VARS), **CFG).to(device)
    train(base, tr_ds, va_ds, EPOCHS, BS, LR, device, f"c5b{args.seed}")

    recs = load_setb(mean, std)
    packs = build_screen_packs(recs, seed=0)
    maes, tr, sg, ev = screen_base(base, packs, device)
    mc = screen_mc(base, packs, device)

    members = []
    for k in range(ENS):
        torch.manual_seed(1000 * args.seed + 100 + k)
        np.random.seed(1000 * args.seed + 100 + k)
        m = PilotModel(len(VARS), **CFG).to(device)
        train(m, tr_ds, va_ds, EPOCHS, BS, LR, device, f"c5e{args.seed}.{k}")
        members.append(m)
    ens_maes, ens_t = screen_ens(members, packs, device)
    del members
    torch.cuda.empty_cache()

    head = train_posthoc(base, tr_ds, device, BS)
    ph = screen_posthoc(base, head, packs, device)

    np.savez(f"cohort5_seed{args.seed}.npz", maes=maes, trSigmaV=tr, sigma=sg,
             evidence=ev, mc=mc, ens_maes=ens_maes, ens_trust=ens_t, posthoc=ph)
    R = {"seed": args.seed, "minutes": (time.time() - t0) / 60}
    for name, trust, err in [("trSigmaV", tr, maes), ("sigma", sg, maes),
                             ("evidence", ev, maes), ("mc", mc, maes),
                             ("posthoc", ph, maes), ("ensemble", ens_t, ens_maes)]:
        s, _, _ = analyse(err, trust)
        R[name] = s
    with open(f"results_cohort5_seed{args.seed}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"COHORT5_SEED{args.seed}_DONE trSV {R['trSigmaV']['spearman_patient']:.3f} "
          f"mc {R['mc']['spearman_patient']:.3f} ens {R['ensemble']['spearman_patient']:.3f} "
          f"ph {R['posthoc']['spearman_patient']:.3f} ({R['minutes']:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
