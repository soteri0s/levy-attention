"""WOW suite for the experimental section. One base training run, then:

  (A) demo records: continuous prediction curve + calibrated sigma-hat band on a
      dense time grid, from ONE forward pass, for hand-picked patient/variable
      pairs; matched MC-dropout(20) band on the same grid for comparison.
  (B) coverage-degradation stress test: hide 0/30/50/70/80/90% of the CONTEXT
      observations of the test set (targets fixed) and record mean |error|,
      mean sigma-hat, mean Lambda at each level.
  (C) measured wall-clock cost accounting for the same deliverable (per-query
      error bars on the full test set): ours (1 pass), MC dropout (20 passes),
      K-draw (50 count redraws).  Training time recorded for the ensemble row.

Outputs: demo_records.npz, stress.json, cost.json.  ~25 min on a 3090.
"""
from __future__ import annotations
import json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from train_pilot import train
from run_crps import predict_all, fit_scale, sample_K

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
SEED, FRAC, EPOCHS, BS, LR = 0, 0.3, 60, 64, 3e-4


def make_split(rec, mean, std, i, seed=0, frac=0.3, m_max=128):
    """Reproduce InterpolationDataset's split for record i (resample off)."""
    t, v, x = rec
    x = (x - mean[v]) / std[v]
    s = len(t)
    rs = np.random.RandomState((seed + i * 9973) % 2**31)
    n_tgt = max(1, min(int(frac * s), m_max))
    tgt = np.zeros(s, bool)
    tgt[rs.choice(s, n_tgt, replace=False)] = True
    return (t[~tgt], v[~tgt], x[~tgt]), (t[tgt], v[tgt], x[tgt])


def batch_from(ctx, q_time, q_var, n_max, device):
    ot, ov, ox = ctx
    n = len(ot)
    def pad1(a, size, dt):
        out = np.zeros(size, dt); out[:len(a)] = a; return out
    b = {
        "obs_time": pad1(ot, n_max, np.float32),
        "obs_var": pad1(ov, n_max, np.int64),
        "obs_val": pad1(ox, n_max, np.float32),
        "obs_mask": pad1(np.ones(n), n_max, np.float32).astype(bool),
        "q_time": q_time.astype(np.float32),
        "q_var": q_var.astype(np.int64),
        "q_val": np.zeros_like(q_time, dtype=np.float32),
        "q_mask": np.ones_like(q_time, dtype=bool),
    }
    return {k: torch.from_numpy(np.asarray(v)).unsqueeze(0).to(device) for k, v in b.items()}


@torch.no_grad()
def mc_band(model, batch, K=20):
    model.train()                      # dropout ON
    model.dec.mode = "mean"
    preds = [model(batch)[0].cpu().numpy() for _ in range(K)]
    model.eval()
    return np.stack(preds).std(0)[0]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED); np.random.seed(SEED)
    splits, mean, std = load_all(seed=SEED)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                seed=SEED, resample_each_epoch=res)
    tr, va, te = mk(splits["train"], True), mk(splits["val"], False), mk(splits["test"], False)
    va_dl = DataLoader(va, batch_size=BS)
    te_dl = DataLoader(te, batch_size=BS)

    model = PilotModel(len(VARS), **CFG).to(device)
    t0 = time.time()
    train(model, tr, va, EPOCHS, BS, LR, device, "wowbase")
    train_minutes = (time.time() - t0) / 60
    torch.save(model.state_dict(), "wow_base.pt")

    # calibration of sigma-hat AND of the MC spread, both on validation
    mu_v, y_v, sig_v = predict_all(model, va_dl, device)
    a_s, b_s = fit_scale(sig_v["sigma"], mu_v, y_v)
    # collect mc spread on val (20 passes)
    model.dec.mode = "mean"
    mcs, mus, ys = [], [], []
    for batch in va_dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            model.train()
            P = np.stack([model(batch)[0].cpu().numpy() for _ in range(20)])
            model.eval()
            mu, _, _ = model(batch)
        m = batch["q_mask"].cpu().numpy().astype(bool)
        mcs.append(P.std(0)[m]); mus.append(mu.cpu().numpy()[m])
        ys.append(batch["q_val"].cpu().numpy()[m])
    mc_v = np.concatenate(mcs)
    a_m, b_m = fit_scale(mc_v, np.concatenate(mus), np.concatenate(ys))
    print(f"calib sigma ({a_s:.2f},{b_s:.3f})  mc ({a_m:.2f},{b_m:.3f})", flush=True)

    # ---------- (A) demo records ----------
    recs = splits["test"]
    order = np.argsort([-len(r[0]) for r in recs])[:12]
    out = {}
    kept = 0
    for i in order:
        ctx, tgt = make_split(recs[i], mean, std, int(i), seed=SEED, frac=FRAC)
        for var in range(len(VARS)):
            ct = ctx[0][ctx[1] == var]; cx = ctx[2][ctx[1] == var]
            tt = tgt[0][tgt[1] == var]; tx = tgt[2][tgt[1] == var]
            if len(ct) < 6 or len(tt) < 4:
                continue
            g = np.linspace(0, 1, 240)
            batch = batch_from(ctx, g, np.full(240, var), 512, device)
            model.eval()
            with torch.no_grad():
                mu, _, sig = model(batch)
            mc = mc_band(model, batch, K=20)
            key = f"r{i}_v{var}"
            out[key] = dict(
                grid=g, mu=mu[0].cpu().numpy(),
                band_sig=a_s * sig["sigma"][0].cpu().numpy() + b_s,
                band_mc=a_m * mc + b_m,
                Lam=sig["Lambda"][0].cpu().numpy(),
                obs_t=ct, obs_x=cx, tgt_t=tt, tgt_x=tx,
                var=var, varname=VARS[var])
            kept += 1
        if kept >= 24:
            break
    np.savez("demo_records.npz",
             **{f"{k}__{f}": v for k, d in out.items() for f, v in d.items()})
    print(f"demo_records.npz: {kept} (record,var) panels", flush=True)

    # ---------- (B) stress test ----------
    stress = {}
    for keep in (1.0, 0.7, 0.5, 0.3, 0.2, 0.1):
        rng = np.random.RandomState(123)
        errs, sigs_l, lams = [], [], []
        model.eval()
        for batch in te_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            if keep < 1.0:
                m = batch["obs_mask"]
                drop = torch.from_numpy(rng.rand(*m.shape) > keep).to(device)
                nm = m & ~drop
                dead_rows = nm.sum(1) == 0
                if dead_rows.any():          # keep one original obs per dead row
                    first = m.float().argmax(1)
                    nm[dead_rows, first[dead_rows]] = True
                batch["obs_mask"] = nm
            with torch.no_grad():
                mu, _, sig = model(batch)
            qm = batch["q_mask"]
            errs.append((mu - batch["q_val"]).abs()[qm].cpu().numpy())
            sigs_l.append(sig["sigma"][qm].cpu().numpy())
            lams.append(sig["Lambda"][qm].cpu().numpy())
        e = np.concatenate(errs); s = np.concatenate(sigs_l); L = np.concatenate(lams)
        from scipy.stats import spearmanr
        stress[str(keep)] = dict(mae=float(e.mean()), sigma=float(s.mean()),
                                 sigma_cal=float((a_s * s + b_s).mean()),
                                 Lambda=float(L.mean()),
                                 rho=float(spearmanr(s, e)[0]))
        print(f"[keep {keep}] mae {e.mean():.4f} sigma {s.mean():.4f} "
              f"Lam {L.mean():.1f} rho {stress[str(keep)]['rho']:.3f}", flush=True)
    with open("stress.json", "w") as f:
        json.dump(stress, f, indent=2)

    # ---------- (C) wall-clock cost ----------
    def timed(fn):
        torch.cuda.synchronize() if device == "cuda" else None
        t = time.time(); fn()
        torch.cuda.synchronize() if device == "cuda" else None
        return time.time() - t

    model.eval()
    cost = {"train_minutes_one_model": train_minutes}
    cost["ours_1pass_s"] = timed(lambda: predict_all(model, te_dl, device))
    def mc20():
        model.dec.mode = "mean"
        with torch.no_grad():
            for _ in range(20):
                model.train()
                for batch in te_dl:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    model(batch)
        model.eval()
    cost["mc_dropout20_s"] = timed(mc20)
    cost["kdraw50_s"] = timed(lambda: sample_K(model, te_dl, device, 50))
    cost["n_test_queries"] = int(sum(b["q_mask"].sum().item() for b in te_dl))
    with open("cost.json", "w") as f:
        json.dump(cost, f, indent=2)
    print("cost:", cost, flush=True)
    print("WOW_SUITE_DONE")


if __name__ == "__main__":
    main()
