"""PhysioNet 2012 (set-a) loader for the E2 interpolation pilot.

Open access, no credentialing:
    https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz  (~average 70MB)

Task (interpolation, per-query ground truth):
  For each ICU record we take all (time, variable, value) observations over 48h,
  z-score per variable with TRAIN statistics, and randomly hide `target_frac`
  of the observed points.  The model conditions on the remaining points and must
  predict each hidden value at its (time, variable) query.  Every query therefore
  carries exact ground truth -- the property generation could never give us.

This is deliberately self-contained (no dependency on the t-PatchGNN repo) so the
pilot runs on a fresh RunPod pod with one command.  For the full E1 accuracy table
you will later switch to t-PatchGNN's processed splits to quote their protocol;
the pilot's job is only the uncertainty question.
"""
from __future__ import annotations
import os
import tarfile
import urllib.request
import numpy as np
import torch
from torch.utils.data import Dataset

URL = "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz?download"

# 35 time-varying variables of the challenge (descriptors excluded)
VARS = ["Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN", "Cholesterol",
        "Creatinine", "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR",
        "K", "Lactate", "Mg", "MAP", "MechVent", "Na", "NIDiasABP", "NIMAP",
        "NISysABP", "PaCO2", "PaO2", "pH", "Platelets", "RespRate", "SaO2",
        "SysABP", "Temp", "TroponinI", "TroponinT", "Urine", "WBC"]
VIDX = {v: i for i, v in enumerate(VARS)}


def download(root: str = "data/physionet2012") -> str:
    os.makedirs(root, exist_ok=True)
    tgz = os.path.join(root, "set-a.tar.gz")
    if not os.path.exists(os.path.join(root, "set-a")):
        if not os.path.exists(tgz):
            print("downloading set-a.tar.gz ...")
            urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as tf:
            tf.extractall(root)
    return os.path.join(root, "set-a")


def parse_record(path: str):
    """-> (times[s], var_idx[s], values[s]) with times normalised to [0,1] over 48h."""
    ts, vs, xs = [], [], []
    with open(path) as f:
        next(f)  # header
        for line in f:
            t, param, val = line.strip().split(",")
            if param not in VIDX:
                continue
            try:
                x = float(val)
            except ValueError:
                continue
            if x < 0:            # challenge uses -1 for missing
                continue
            hh, mm = t.split(":")
            ts.append((int(hh) * 60 + int(mm)) / (48 * 60))
            vs.append(VIDX[param])
            xs.append(x)
    return np.array(ts, np.float32), np.array(vs, np.int64), np.array(xs, np.float32)


def load_all(root: str = "data/physionet2012", min_obs: int = 40,
             max_obs: int = 512, seed: int = 0):
    d = download(root)
    files = sorted(os.listdir(d))
    recs = []
    for fn in files:
        t, v, x = parse_record(os.path.join(d, fn))
        if len(t) < min_obs:
            continue
        if len(t) > max_obs:                      # subsample very dense records
            # deterministic per-file seed (Python's hash() is process-randomised)
            import zlib
            rng = np.random.RandomState(zlib.crc32(fn.encode()) % 2**31)
            idx = np.sort(rng.choice(len(t), max_obs, replace=False))
            t, v, x = t[idx], v[idx], x[idx]
        recs.append((t, v, x))
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(recs))
    n_tr = int(0.7 * len(recs)); n_va = int(0.15 * len(recs))
    splits = {"train": [recs[i] for i in order[:n_tr]],
              "val":   [recs[i] for i in order[n_tr:n_tr + n_va]],
              "test":  [recs[i] for i in order[n_tr + n_va:]]}
    # per-variable z-score stats from TRAIN only
    sums = np.zeros(len(VARS)); sqs = np.zeros(len(VARS)); cnt = np.zeros(len(VARS))
    for t, v, x in splits["train"]:
        np.add.at(sums, v, x); np.add.at(sqs, v, x * x); np.add.at(cnt, v, 1)
    mean = sums / np.maximum(cnt, 1)
    std = np.sqrt(np.maximum(sqs / np.maximum(cnt, 1) - mean ** 2, 1e-6))
    std[cnt < 10] = 1.0
    return splits, mean.astype(np.float32), std.astype(np.float32)


class InterpolationDataset(Dataset):
    """Each item: conditioning set + hidden queries with ground truth.

    Returns dict of fixed-size padded tensors:
      obs_time (n,) obs_var (n,) obs_val (n,) obs_mask (n,)
      q_time (m,)  q_var (m,)  q_val (m,)  q_mask (m,)
    """

    def __init__(self, records, mean, std, target_frac=0.3, n_max=512, m_max=128,
                 seed=0, resample_each_epoch=True):
        self.recs, self.mean, self.std = records, mean, std
        self.target_frac, self.n_max, self.m_max = target_frac, n_max, m_max
        self.seed = seed
        self.resample = resample_each_epoch
        self.epoch = 0

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        t, v, x = self.recs[i]
        x = (x - self.mean[v]) / self.std[v]
        s = len(t)
        rs = np.random.RandomState((self.seed + i * 9973 +
                                    (self.epoch * 7919 if self.resample else 0)) % 2**31)
        n_tgt = max(1, min(int(self.target_frac * s), self.m_max))
        tgt = np.zeros(s, bool)
        tgt[rs.choice(s, n_tgt, replace=False)] = True
        ot, ov, ox = t[~tgt], v[~tgt], x[~tgt]
        qt, qv, qx = t[tgt], v[tgt], x[tgt]

        def pad(a, size, dt):
            out = np.zeros(size, dt); out[:len(a)] = a[:size]; return out

        return {
            "obs_time": torch.from_numpy(pad(ot, self.n_max, np.float32)),
            "obs_var":  torch.from_numpy(pad(ov, self.n_max, np.int64)),
            "obs_val":  torch.from_numpy(pad(ox, self.n_max, np.float32)),
            "obs_mask": torch.from_numpy(pad(np.ones(len(ot)), self.n_max, np.float32)).bool(),
            "q_time":   torch.from_numpy(pad(qt, self.m_max, np.float32)),
            "q_var":    torch.from_numpy(pad(qv, self.m_max, np.int64)),
            "q_val":    torch.from_numpy(pad(qx, self.m_max, np.float32)),
            "q_mask":   torch.from_numpy(pad(np.ones(len(qt)), self.m_max, np.float32)).bool(),
        }
