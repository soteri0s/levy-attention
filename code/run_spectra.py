"""Does the mollifier's blind spot bind on the real datasets?

A Gaussian mollifier of scale eps_t attenuates a component of frequency f by
exp(-2 pi^2 eps_t^2 f^2); at the default eps_t = 1/16 the half-power cutoff is
f_c = 3.0 cycles per window. We ask how much of each dataset's spectral power
lies above f_c, and -- the part that matters -- how that compares with the same
series after its values are permuted, which destroys temporal structure while
preserving the sampling pattern and the frequency grid. The permuted series is
the null: any excess of low-frequency power in the real series over the null is
predictable structure that the mollifier passes.

Output: results_spectra.json
"""
from __future__ import annotations
import json, math
import numpy as np
from scipy.signal import lombscargle

from data_physionet import load_all
from data_ushcn_interp import load_ushcn

EPS_T = 1.0 / 16.0
FREQS = np.linspace(0.3, 12.0, 160)          # cycles per normalised window
F_C   = math.sqrt(math.log(2) / (2 * math.pi ** 2 * EPS_T ** 2))


def frac_above(recs, n_rec=300, min_pts=25, shuffle=False, seed=0):
    out, rng = [], np.random.RandomState(seed)
    for i in rng.choice(len(recs), min(n_rec, len(recs)), replace=False):
        t, v, x = recs[i]
        for c in np.unique(v):
            m = v == c
            if m.sum() < min_pts:
                continue
            tt, xx = t[m].astype(float), x[m].astype(float)
            if tt.max() - tt.min() < 1e-6:
                continue
            tt = (tt - tt.min()) / (tt.max() - tt.min())
            xx = xx - xx.mean()
            if xx.std() < 1e-9:
                continue
            if shuffle:
                xx = rng.permutation(xx)
            p = lombscargle(tt, xx, 2 * np.pi * FREQS, normalize=True)
            s = p.sum()
            if s > 0:
                out.append(p[FREQS > F_C].sum() / s)
    return np.array(out)


def main():
    splits, _, _ = load_all()
    su, _, _ = load_ushcn(seed=0)
    R = {"eps_t": EPS_T, "f_c_cycles_per_window": round(F_C, 3),
         "attenuation": {str(f): round(math.exp(-2 * math.pi ** 2 * EPS_T ** 2 * f ** 2), 4)
                         for f in (1, 3, 6, 9)},
         "datasets": {}}
    for name, recs in [("physionet", splits["train"]), ("ushcn", su["train"])]:
        real, null = frac_above(recs), frac_above(recs, shuffle=True)
        R["datasets"][name] = {
            "median_power_above_fc": round(float(np.median(real)), 4),
            "median_power_above_fc_null": round(float(np.median(null)), 4),
            "excess_structure_below_fc_pts": round(float(100 * (np.median(null) - np.median(real))), 2),
            "n_series": int(real.size)}
        print(name, R["datasets"][name], flush=True)
    json.dump(R, open("results_spectra.json", "w"), indent=2)
    print("SPECTRA_DONE", flush=True)


if __name__ == "__main__":
    main()
