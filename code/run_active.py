"""E4-lite: active measurement acquisition guided by the free signals.

Protocol (per test record):
  - all observations P of the record are split ONCE (seeded) into
      context C0   : 20% of P, the initial context
      eval set E   : 30% of P, fixed, never acquirable; error is always
                     measured on E, so curves are comparable across rounds
      pool U       : the remaining 50%, the acquirable candidates
  - for B rounds: one forward pass with context C and queries U + E gives
    predictions and per-query signals; the policy picks ONE candidate from U;
    its true value is revealed and appended to C.
  - metric: MAE on E after each round, averaged over records.

Policies (all operate on the same forward pass):
  sigma       argmax sigma_hat(q) over U            (ours, the headline)
  trSigmaV    argmax trSigmaV(q)                    (disagreement only)
  invLambda   argmax 1/Lambda_q                     (evidence only)
  random      uniform over U
  unif_time   round-robin over variables; within the variable, the candidate
              farthest in time from that variable's current context
  density     variable with fewest context points; within it, farthest gap
              (the strongest trivial heuristic)
  oracle      argmax true |error| over U            (upper bound; uses labels)

Training: one model per dataset, target fraction resampled per record per
epoch from U(0.3, 0.8) so the model sees the whole acquisition trajectory
of context densities.

Usage:
  python run_active.py --dataset physionet --rounds 40
  python run_active.py --dataset ushcn --rounds 30
Outputs: results_active_<ds>.json (+ trained ckpt active_<ds>.pt)
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from model import PilotModel

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
POLICIES = ["sigma", "sigma_rr", "trSigmaV", "invLambda", "random",
            "unif_time", "density", "oracle"]


# ---------------------------------------------------------------- datasets
def physionet_records():
    from data_physionet import load_all
    splits, mean, std = load_all(seed=0)
    def conv(recs):
        out = []
        for t, v, x in recs:
            out.append((t.astype(np.float32), v.astype(np.int64),
                        ((x - mean[v]) / std[v]).astype(np.float32)))
        return out
    return conv(splits["train"]), conv(splits["val"]), conv(splits["test"]), 41


def ushcn_records():
    """Raw (t, var, value) triplets from t-PatchGNN's USHCN csv (monthly
    chunks; 5 variables), z-scored on train, times normalised per chunk."""
    import pandas as pd
    df = pd.read_csv("data/ushcn/raw/small_chunked_sporadic.csv", index_col=0)
    value_cols = [c for c in df.columns if c.startswith("Value")]
    mask_cols = ["Mask" + c[5:] for c in value_cols]
    vals = df[value_cols].values.astype(np.float32)
    masks = df[mask_cols].values.astype(bool)
    ids = df.index.values.astype(np.int64)
    tt = df["Time"].values.astype(np.float32)
    recs = []
    for uid in np.unique(ids):
        sel = ids == uid
        t, V, M = tt[sel], vals[sel], masks[sel]
        span = max(t.max() - t.min(), 1e-6)
        tn = (t - t.min()) / span
        rt, rv, rx = [], [], []
        for k in range(5):
            m = M[:, k]
            rt.append(tn[m]); rv.append(np.full(m.sum(), k)); rx.append(V[m, k])
        t_all = np.concatenate(rt); v_all = np.concatenate(rv).astype(np.int64)
        x_all = np.concatenate(rx)
        if len(t_all) >= 40:
            recs.append((t_all.astype(np.float32), v_all, x_all.astype(np.float32)))
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(recs))
    n_tr, n_va = int(0.7 * len(recs)), int(0.15 * len(recs))
    tr = [recs[i] for i in idx[:n_tr]]
    va = [recs[i] for i in idx[n_tr:n_tr + n_va]]
    te = [recs[i] for i in idx[n_tr + n_va:]]
    # z-score per variable from train
    mean = np.zeros(5, np.float32); std = np.ones(5, np.float32)
    allv = [np.concatenate([x[v == k] for _, v, x in tr]) for k in range(5)]
    for k in range(5):
        mean[k] = allv[k].mean(); std[k] = allv[k].std() + 1e-6
    def norm(rs):
        return [(t, v, ((x - mean[v]) / std[v]).astype(np.float32)) for t, v, x in rs]
    return norm(tr), norm(va), norm(te), 5


# ------------------------------------------------------------ training data
class VarFracDataset(Dataset):
    """Interpolation pairs with target fraction ~ U(lo, hi) per record/epoch."""

    def __init__(self, recs, n_max, m_max, lo=0.3, hi=0.8, seed=0):
        self.recs, self.n_max, self.m_max = recs, n_max, m_max
        self.lo, self.hi, self.seed, self.epoch = lo, hi, seed, 0

    def set_epoch(self, e): self.epoch = e
    def __len__(self): return len(self.recs)

    def __getitem__(self, i):
        t, v, x = self.recs[i]
        s = len(t)
        rs = np.random.RandomState((self.seed + i * 9973 + self.epoch * 7919) % 2**31)
        frac = rs.uniform(self.lo, self.hi)
        n_tgt = max(1, min(int(frac * s), self.m_max, s - 2))
        tgt = np.zeros(s, bool)
        tgt[rs.choice(s, n_tgt, replace=False)] = True
        return pack_pair((t[~tgt], v[~tgt], x[~tgt]),
                         (t[tgt], v[tgt], x[tgt]), self.n_max, self.m_max)


def pack_pair(ctx, qry, n_max, m_max):
    def pad(a, size, dt):
        out = np.zeros(size, dt); out[:min(len(a), size)] = a[:size]; return out
    ot, ov, ox = ctx; qt, qv, qx = qry
    return {
        "obs_time": pad(ot, n_max, np.float32), "obs_var": pad(ov, n_max, np.int64),
        "obs_val": pad(ox, n_max, np.float32),
        "obs_mask": pad(np.ones(len(ot)), n_max, np.float32).astype(bool),
        "q_time": pad(qt, m_max, np.float32), "q_var": pad(qv, m_max, np.int64),
        "q_val": pad(qx, m_max, np.float32),
        "q_mask": pad(np.ones(len(qt)), m_max, np.float32).astype(bool),
    }


def train_model(recs_tr, recs_va, n_vars, n_max, m_max, epochs, device, tag):
    model = PilotModel(n_vars, **CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    tr = VarFracDataset(recs_tr, n_max, m_max)
    va = VarFracDataset(recs_va, n_max, m_max, lo=0.5, hi=0.5, seed=1)
    best, best_state = np.inf, None
    for ep in range(epochs):
        tr.set_epoch(ep)
        model.train()
        for batch in DataLoader(tr, batch_size=64, shuffle=True):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            mu, _, _ = model(batch)
            m = batch["q_mask"]
            loss = ((mu - batch["q_val"]) ** 2 * m).sum() / m.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        errs = []
        with torch.no_grad():
            for batch in DataLoader(va, batch_size=64):
                batch = {k: v.to(device) for k, v in batch.items()}
                mu, _, _ = model(batch)
                m = batch["q_mask"]
                errs.append((mu - batch["q_val"]).abs()[m].cpu().numpy())
        vmae = np.concatenate(errs).mean()
        if vmae < best:
            best = vmae
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0:
            print(f"[{tag}] ep {ep} val mae {vmae:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model


# ------------------------------------------------------------ acquisition
class RecState:
    __slots__ = ("t", "v", "x", "ctx", "pool", "ev", "rr")

    def __init__(self, rec, rng):
        t, v, x = rec
        self.t, self.v, self.x = t, v, x
        s = len(t)
        order = rng.permutation(s)
        n_ctx = max(2, int(0.2 * s))
        n_ev = max(2, int(0.3 * s))
        self.ctx = list(order[:n_ctx])
        self.ev = list(order[n_ctx:n_ctx + n_ev])
        self.pool = list(order[n_ctx + n_ev:])
        self.rr = 0


def batch_states(states, n_max, m_max, device):
    packs = []
    for st in states:
        ctx = (st.t[st.ctx], st.v[st.ctx], st.x[st.ctx])
        qidx = st.pool + st.ev
        qry = (st.t[qidx], st.v[qidx], st.x[qidx])
        packs.append(pack_pair(ctx, qry, n_max, m_max))
    return {k: torch.from_numpy(np.stack([p[k] for p in packs])).to(device)
            for k in packs[0]}


def pick(policy, st, sig_row, err_row, rng):
    """Index into st.pool of the chosen candidate."""
    P = len(st.pool)
    if P == 0:
        return None
    if policy == "random":
        return rng.randint(P)
    if policy == "oracle":
        return int(np.argmax(err_row[:P]))
    if policy in ("sigma", "trSigmaV", "invLambda"):
        key = {"sigma": "sigma", "trSigmaV": "trSigmaV", "invLambda": "U"}[policy]
        return int(np.argmax(sig_row[key][:P]))
    if policy == "sigma_rr":
        vp_all = st.v[st.pool]
        vars_avail = np.unique(vp_all)
        target_var = vars_avail[st.rr % len(vars_avail)]
        st.rr += 1
        cand = np.where(vp_all == target_var)[0]
        sc = sig_row["sigma"][:P][cand]
        return int(cand[int(np.argmax(sc))])
    tp = st.t[st.pool]; vp = st.v[st.pool]
    tc = st.t[st.ctx]; vc = st.v[st.ctx]
    if policy == "unif_time":
        target_var = rng.choice(np.unique(vp))
    else:                                     # density: fewest context points
        vars_p = np.unique(vp)
        counts = np.array([(vc == k).sum() for k in vars_p])
        target_var = vars_p[int(np.argmin(counts))]
    cand = np.where(vp == target_var)[0]
    same_ctx = tc[vc == target_var]
    if len(same_ctx) == 0:
        return int(cand[0])
    gaps = np.array([np.abs(same_ctx - tp[c]).min() for c in cand])
    return int(cand[int(np.argmax(gaps))])


@torch.no_grad()
def run_policy(model, recs, policy, rounds, n_max, m_max, device, seed=7, bs=64):
    rng_master = np.random.RandomState(seed)
    states = [RecState(r, np.random.RandomState(seed + 13 * i))
              for i, r in enumerate(recs)]
    rng_pick = np.random.RandomState(seed + 999)
    curve = []
    model.eval(); model.dec.mode = "mean"
    for rnd in range(rounds + 1):
        ev_errs = []
        for lo in range(0, len(states), bs):
            chunk = states[lo:lo + bs]
            batch = batch_states(chunk, n_max, m_max, device)
            mu, _, sig = model(batch)
            mu = mu.cpu().numpy()
            sg = {k: v.cpu().numpy() for k, v in sig.items()}
            for bi, st in enumerate(chunk):
                P, E = len(st.pool), len(st.ev)
                if P + E > m_max:      # safety: truncated pack; skip extras
                    E = max(0, m_max - P)
                truth = np.concatenate([st.x[st.pool], st.x[st.ev]])[:m_max]
                err_all = np.abs(mu[bi][:len(truth)] - truth)
                ev_errs.append(err_all[P:P + E])
                if rnd < rounds:
                    row_sig = {k: sg[k][bi] for k in sg}
                    j = pick(policy, st, row_sig, err_all, rng_pick)
                    if j is not None:
                        st.ctx.append(st.pool.pop(j))
        curve.append(float(np.concatenate(ev_errs).mean()))
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["physionet", "ushcn"], default="physionet")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--max-test", type=int, default=800)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); np.random.seed(0)

    if args.dataset == "physionet":
        tr, va, te, n_vars = physionet_records()
        n_max, m_max = 512, 512
    else:
        tr, va, te, n_vars = ushcn_records()
        n_max, m_max = 320, 384
    te = te[:args.max_test]
    print(f"{args.dataset}: {len(tr)}/{len(va)}/{len(te)} records, D={n_vars}", flush=True)

    model = train_model(tr, va, n_vars, n_max, m_max, args.epochs, device,
                        args.dataset)
    torch.save(model.state_dict(), f"active_{args.dataset}.pt")

    R = {"config": vars(args)}
    t0 = time.time()
    for pol in POLICIES:
        c = run_policy(model, te, pol, args.rounds, n_max, m_max, device)
        R[pol] = c
        print(f"[{pol}] start {c[0]:.4f} end {c[-1]:.4f}", flush=True)
    R["minutes"] = (time.time() - t0) / 60
    with open(f"results_active_{args.dataset}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"ACTIVE_DONE {args.dataset} ({R['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
