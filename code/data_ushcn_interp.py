"""USHCN interpolation data for the pilot suite: the benchmark's processed
station records (1{,}114 stations, 5 variables, ~48 months), flattened to
(t, var, value) triplets with time normalised to [0,1]. Per-variable z-scoring
from the train split's statistics. 70/15/15 record split by seed; 30% hidden
targets per record via InterpolationDataset (all records fit n_max=512, so no
record subsampling exists on this dataset).
"""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import InterpolationDataset

N_VARS_USHCN = 5
T_MAX = 48.0
PATH = "data/ushcn/processed/ushcn.pt"


def load_ushcn(seed=0, path=PATH):
    d = torch.load(path, map_location="cpu", weights_only=False)
    recs = []
    for rid, tt, vv, mm in d:
        m = mm.bool().numpy()
        tt = tt.numpy().astype(np.float32) / T_MAX
        vv = vv.numpy().astype(np.float32)
        ts, vs, xs = [], [], []
        for j in range(N_VARS_USHCN):
            sel = m[:, j]
            ts.append(tt[sel]); vs.append(np.full(sel.sum(), j, np.int64))
            xs.append(vv[sel, j])
        t = np.concatenate(ts); v = np.concatenate(vs); x = np.concatenate(xs)
        o = np.argsort(t, kind="stable")
        recs.append((t[o], v[o], x[o]))
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(recs))
    n_tr, n_va = int(0.7 * len(recs)), int(0.15 * len(recs))
    splits = {"train": [recs[i] for i in idx[:n_tr]],
              "val": [recs[i] for i in idx[n_tr:n_tr + n_va]],
              "test": [recs[i] for i in idx[n_tr + n_va:]]}
    mean = np.zeros(N_VARS_USHCN, np.float32)
    std = np.ones(N_VARS_USHCN, np.float32)
    for j in range(N_VARS_USHCN):
        vals = np.concatenate([x[v == j] for t, v, x in splits["train"]])
        mean[j] = vals.mean(); std[j] = max(vals.std(), 1e-6)
    return splits, mean, std


def make_data_ushcn(seed, bs):
    splits, mean, std = load_ushcn(seed=seed)
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, seed=seed,
                                                resample_each_epoch=res)
    tr = mk(splits["train"], True)
    va = mk(splits["val"], False)
    te = mk(splits["test"], False)
    return tr, va, te, DataLoader(te, batch_size=bs)
