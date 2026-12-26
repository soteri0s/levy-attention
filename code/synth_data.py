"""Controlled synthetic IMTS: coverage and value-conflict as INDEPENDENT knobs.

The paper's decomposition predicts that the two factors of eq. (12) answer to
two different causes of error:

    evidence  1/Lambda_q   <- the query finds too little relevant mass
    disagreement tr Sigma_V <- the query finds mass that conflicts

On real data those causes are confounded: PhysioNet and USHCN differ in
density *and* in everything else. Here they are dialled separately.

Per record r we draw u_r, w_r ~ U[0,1] and set

    coverage:  n_r    = N_BASE   * (1 - a_cov  * u_r * COV_DEPTH)   (fewer observations)
    conflict:  band_r = BAND_LOW + a_conf * w_r * (BAND_HIGH-BAND_LOW) (rougher latent)

The conflict knob is the *roughness of the latent*, not observation noise. Noise
on a held-out target is unrankable by construction -- its realisation is
independent of everything the model sees -- so dialling it up merely dilutes
every correlation, ours included. Roughness instead makes neighbouring
observations genuinely disagree: tr Sigma_V rises, interpolation gets
systematically harder, and the resulting error is predictable. Key positions,
and hence Lambda, are untouched by it.

so a_cov = 0 makes every record equally covered and a_conf = 0 makes every
record equally clean.  A signal cannot correlate with error along an axis that
does not vary, so the prediction is a pair of one-directional gradients.

Latents are band-limited sums of sines (smooth, interpolable); records are
emitted as the same (t, var, value) triplets the real loaders produce, so the
identical InterpolationDataset, model and evaluation code run on them.
"""
from __future__ import annotations
import numpy as np

N_VARS      = 8
N_BASE      = 240      # observations per record at full coverage
COV_DEPTH   = 0.80     # a_cov=1 -> density spans [0.20, 1.0] x N_BASE
S_BASE      = 0.05     # small fixed observation noise, identical everywhere
N_FREQ      = 4        # sines per channel
BAND_LOW    = 1.0      # band limit at zero conflict  (smooth, easy to interpolate)
BAND_HIGH   = 9.0      # band limit at full conflict  (rough, neighbours disagree)


def _latent(rs, band, n_vars=N_VARS):
    """Per-channel latent f_c(t) on [0,1]: sum of N_FREQ sines up to `band`."""
    amp   = rs.uniform(0.4, 1.0, size=(n_vars, N_FREQ))
    freq  = rs.uniform(0.5, band, size=(n_vars, N_FREQ))
    phase = rs.uniform(0, 2 * np.pi, size=(n_vars, N_FREQ))
    def f(t, c):
        return float(np.sum(amp[c] * np.sin(2 * np.pi * freq[c] * t + phase[c])))
    return f


def make_records(n_records, a_cov, a_conf, seed, n_vars=N_VARS):
    """-> (records, levels) with records as (t, var, value) triplet arrays."""
    rs = np.random.RandomState(seed)
    recs, levels = [], []
    for i in range(n_records):
        u, w = rs.uniform(), rs.uniform()
        n_obs = max(24, int(round(N_BASE * (1.0 - a_cov * u * COV_DEPTH))))
        band  = BAND_LOW + a_conf * w * (BAND_HIGH - BAND_LOW)
        sigma = S_BASE
        f = _latent(rs, band, n_vars)
        t = np.sort(rs.uniform(0, 1, size=n_obs)).astype(np.float32)
        v = rs.randint(0, n_vars, size=n_obs).astype(np.int64)
        x = np.array([f(tt, cc) for tt, cc in zip(t, v)], dtype=np.float32)
        x = x + rs.normal(0.0, sigma, size=n_obs).astype(np.float32)
        recs.append((t, v, x))
        levels.append({"n_obs": n_obs, "band": band, "sigma": sigma, "u": u, "w": w})
    return recs, levels


def train_stats(recs, n_vars=N_VARS):
    mean = np.zeros(n_vars, np.float32); std = np.ones(n_vars, np.float32)
    for j in range(n_vars):
        vals = np.concatenate([x[v == j] for t, v, x in recs if (v == j).any()])
        mean[j] = vals.mean(); std[j] = max(vals.std(), 1e-6)
    return mean, std
