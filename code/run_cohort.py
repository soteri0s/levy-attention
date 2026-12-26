"""Cohort screening: the set-a-trained model triages the UNSEEN set-b cohort.

PhysioNet 2012 set-b (4,000 records never touched by training, validation, or
any tuning decision in this paper) is streamed through the set-a-trained
checkpoint (wow_base.pt).  Two measurements:

  (1) SCREENING.  Per record: 70% of observations condition, 30% are hidden
      targets.  One forward pass per batch yields per-patient MAE and the
      per-patient trust score = mean calibrated sigma-hat over its queries
      (calibration a,b fitted once on set-a validation; set-b contributes
      nothing).  Deliverables: patient-level Spearman(trust, error),
      patient-level risk-coverage curve (retain the x% most trusted), decile
      statistics, and the measured wall-clock of the full screening pass.

  (2) CONTINUUM.  Every record is queried on the full dense grid
      (36 variables x 288 ten-minute steps = 10,368 queries per record) with
      uncertainty, timing the total: tens of millions of uncertainty-
      quantified predictions on one consumer GPU.

Outputs: results_cohort.json + cohort_patients.npz
"""
from __future__ import annotations
import json, os, tarfile, time, urllib.request
import numpy as np
import torch

from data_physionet import load_all, parse_record, VARS
from model import PilotModel
from run_crps import fit_scale, predict_all
from torch.utils.data import DataLoader
from data_physionet import InterpolationDataset

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
URL_B = "https://physionet.org/files/challenge-2012/1.0.0/set-b.tar.gz?download"
N_MAX, GRID_T = 512, 288


def download_setb(root="data/physionet2012"):
    os.makedirs(root, exist_ok=True)
    tgz = os.path.join(root, "set-b.tar.gz")
    if not os.path.exists(os.path.join(root, "set-b")):
        if not os.path.exists(tgz):
            print("downloading set-b.tar.gz ...", flush=True)
            urllib.request.urlretrieve(URL_B, tgz)
        with tarfile.open(tgz) as tf:
            tf.extractall(root)
    return os.path.join(root, "set-b")


def load_setb(mean, std, min_obs=20, max_obs=512):
    d = download_setb()
    recs = []
    for fn in sorted(os.listdir(d)):
        t, v, x = parse_record(os.path.join(d, fn))
        if not (min_obs <= len(t) <= max_obs):
            continue
        x = (x - mean[v]) / std[v]
        recs.append((t, v, x.astype(np.float32)))
    return recs


def pack(ctx, qry, n_max, m_max, device):
    def pad(a, size, dt):
        out = np.zeros(size, dt); out[:min(len(a), size)] = a[:size]; return out
    ot, ov, ox = ctx; qt, qv, qx = qry
    b = {"obs_time": pad(ot, n_max, np.float32), "obs_var": pad(ov, n_max, np.int64),
         "obs_val": pad(ox, n_max, np.float32),
         "obs_mask": pad(np.ones(len(ot)), n_max, np.float32).astype(bool),
         "q_time": pad(qt, m_max, np.float32), "q_var": pad(qv, m_max, np.int64),
         "q_val": pad(qx, m_max, np.float32),
         "q_mask": pad(np.ones(len(qt)), m_max, np.float32).astype(bool)}
    return {k: torch.from_numpy(v) for k, v in b.items()}


@torch.no_grad()
def screen(model, recs, a, b, device, bs=64, m_max=192, seed=0):
    """Per-patient MAE and trust score from one pass each."""
    model.eval(); model.dec.mode = "mean"
    packs = []
    rng = np.random.RandomState(seed)
    for t, v, x in recs:
        s = len(t)
        n_tgt = max(1, min(int(0.3 * s), m_max))
        tgt = np.zeros(s, bool)
        tgt[rng.choice(s, n_tgt, replace=False)] = True
        packs.append(pack((t[~tgt], v[~tgt], x[~tgt]),
                          (t[tgt], v[tgt], x[tgt]), N_MAX, m_max, device))
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    maes, trusts, lams, nq = [], [], [], []
    for lo in range(0, len(packs), bs):
        batch = {k: torch.stack([p[k] for p in packs[lo:lo + bs]]).to(device)
                 for k in packs[0]}
        mu, _, sig = model(batch)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            m = qm[i]
            err = (mu[i][m] - batch["q_val"][i][m]).abs()
            maes.append(float(err.mean()))
            trusts.append(float((a * sig["sigma"][i][m] + b).mean()))
            lams.append(float(sig["Lambda"][i][m].mean()))
            nq.append(int(m.sum()))
    if device == "cuda":
        torch.cuda.synchronize()
    secs = time.time() - t0
    return (np.array(maes), np.array(trusts), np.array(lams),
            np.array(nq), secs)


@torch.no_grad()
def continuum(model, recs, device, bs=16):
    """Dense-grid uncertainty for every record; returns (n_queries, seconds)."""
    model.eval(); model.dec.mode = "mean"
    g = np.linspace(0, 1, GRID_T).astype(np.float32)
    qt = np.tile(g, len(VARS))
    qv = np.repeat(np.arange(len(VARS), dtype=np.int64), GRID_T)
    m = len(qt)
    packs = []
    for t, v, x in recs:
        packs.append(pack((t, v, x), (qt, qv, np.zeros(m, np.float32)),
                          N_MAX, m, device))
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    total = 0
    for lo in range(0, len(packs), bs):
        batch = {k: torch.stack([p[k] for p in packs[lo:lo + bs]]).to(device)
                 for k in packs[0]}
        mu, _, sig = model(batch)
        total += int(batch["q_mask"].sum())
    if device == "cuda":
        torch.cuda.synchronize()
    return total, time.time() - t0


def analyse(maes, trusts):
    from scipy.stats import spearmanr
    order = np.argsort(trusts)                      # most trusted first
    sorted_mae = maes[order]
    frac = np.arange(1, len(maes) + 1) / len(maes)
    cum = np.cumsum(sorted_mae) / np.arange(1, len(maes) + 1)
    aurc = float(np.trapezoid(cum, frac))
    rho = float(spearmanr(trusts, maes)[0])
    out = {"spearman_patient": rho, "aurc": aurc,
           "cohort_mean_mae": float(maes.mean()),
           "top50_mae": float(sorted_mae[:len(maes)//2].mean()),
           "bottom10_mae": float(sorted_mae[-len(maes)//10:].mean())}
    out["top50_vs_cohort"] = out["top50_mae"] / out["cohort_mean_mae"]
    out["bottom10_vs_cohort"] = out["bottom10_mae"] / out["cohort_mean_mae"]
    return out, frac, cum


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); np.random.seed(0)

    # set-a: train stats + validation calibration (set-b touches nothing)
    splits, mean, std = load_all(seed=0)
    va = InterpolationDataset(splits["val"], mean, std, target_frac=0.3,
                              seed=0, resample_each_epoch=False)
    model = PilotModel(len(VARS), **CFG).to(device)
    model.load_state_dict(torch.load("wow_base.pt", map_location=device))
    mu_v, y_v, sig_v = predict_all(model, DataLoader(va, batch_size=64), device)
    a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
    print(f"calibration from set-a val: a={a} b={b:.4f}", flush=True)

    recs = load_setb(mean, std)
    print(f"set-b records kept: {len(recs)}", flush=True)

    maes, trusts, lams, nq, secs = screen(model, recs, a, b, device)
    stats, frac, cum = analyse(maes, trusts)
    stats["screen_seconds"] = secs
    stats["screen_queries"] = int(nq.sum())
    print("screening:", json.dumps(stats, indent=1), flush=True)

    n_total, secs_c = continuum(model, recs, device)
    stats["continuum_queries"] = n_total
    stats["continuum_seconds"] = secs_c
    print(f"continuum: {n_total} queries in {secs_c:.1f}s "
          f"({n_total/secs_c/1e6:.2f}M queries/s)", flush=True)

    np.savez("cohort_patients.npz", mae=maes, trust=trusts, lam=lams,
             nq=nq, frac=frac, cum=cum)
    with open("results_cohort.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("COHORT_DONE")


if __name__ == "__main__":
    main()
