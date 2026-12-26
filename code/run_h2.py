"""H2: post-hoc variance head — the zero-accuracy-cost trained baseline.

Freeze the trained point model (wow_base2.pt), fit a small variance head on
top of the frozen pre-head features with Gaussian NLL (mu frozen), so
Delta-MAE = 0 by construction. Evaluate:
 (a) rho/AUSE on the PhysioNet interpolation test set (30% masking, seed 0),
 (b) set-b cohort screening: patient trust = mean predicted s(q), on the SAME
     error stream as the free signals (same frozen checkpoint).

Output: results_h2.json (+ posthoc_head.pt)
"""
from __future__ import annotations
import json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from eval_uncertainty import evaluate_signals
from run_cohort import load_setb, analyse
from run_cohort_full import CFG, SEED, FRAC, BS, build_screen_packs, batches

EPOCHS_HEAD, LR_HEAD = 20, 1e-3


def features(model, batch):
    """Frozen forward returning (mu, feat) with feat = pre-head features."""
    mu, _, _ = model(batch)
    return mu, model.last_features


def main():
    device = "cuda"
    torch.manual_seed(SEED); np.random.seed(SEED)
    splits, mean, std = load_all(seed=SEED)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                seed=SEED, resample_each_epoch=res)
    tr, va, te = mk(splits["train"], True), mk(splits["val"], False), mk(splits["test"], False)

    model = PilotModel(len(VARS), **CFG).to(device)
    model.load_state_dict(torch.load("wow_base2.pt", map_location=device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=1e-4)

    t0 = time.time()
    for ep in range(EPOCHS_HEAD):
        tr.set_epoch(ep)
        dl = DataLoader(tr, batch_size=BS, shuffle=True, num_workers=2)
        tot, nb = 0.0, 0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                mu, feat = features(model, batch)
            logv = head(feat).squeeze(-1).clamp(-8, 6)
            m = batch["q_mask"]
            nll = 0.5 * (logv + (mu - batch["q_val"]) ** 2 / logv.exp())
            loss = (nll * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"[head] ep {ep+1}/{EPOCHS_HEAD} nll {tot/nb:.4f}", flush=True)
    train_min = (time.time() - t0) / 60
    torch.save(head.state_dict(), "posthoc_head.pt")

    # (a) test-set ranking
    head.eval()
    errs, ss = [], []
    with torch.no_grad():
        for batch in DataLoader(te, batch_size=BS):
            batch = {k: v.to(device) for k, v in batch.items()}
            mu, feat = features(model, batch)
            s = (0.5 * head(feat).squeeze(-1).clamp(-8, 6)).exp()
            m = batch["q_mask"]
            errs.append((mu - batch["q_val"]).abs()[m].cpu().numpy())
            ss.append(s[m].cpu().numpy())
    err, s_arr = np.concatenate(errs), np.concatenate(ss)
    ev = evaluate_signals({"posthoc_s": s_arr}, err)["posthoc_s"]
    R = {"train_minutes": train_min, "test_mae": float(err.mean()),
         "delta_mae": 0.0, "test": {"spearman": ev["spearman"], "ause": ev["ause"]}}
    print(f"test: rho {ev['spearman']:.3f} ause {ev['ause']:.3f}", flush=True)

    # (b) cohort screening, same checkpoint & error stream as free signals
    recs = load_setb(mean, std)
    packs = build_screen_packs(recs)
    maes, trusts = [], []
    with torch.no_grad():
        for batch in batches(packs, 64, device):
            mu, feat = features(model, batch)
            s = (0.5 * head(feat).squeeze(-1).clamp(-8, 6)).exp()
            qm = batch["q_mask"]
            for i in range(qm.shape[0]):
                m = qm[i]
                maes.append(float((mu[i][m] - batch["q_val"][i][m]).abs().mean()))
                trusts.append(float(s[i][m].mean()))
    stats, _, _ = analyse(np.array(maes), np.array(trusts))
    R["cohort"] = stats
    print("cohort:", json.dumps(stats), flush=True)

    with open("results_h2.json", "w") as f:
        json.dump(R, f, indent=2)
    print("H2_DONE")


if __name__ == "__main__":
    main()
