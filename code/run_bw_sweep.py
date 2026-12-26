"""Bandwidth sweep: is the disagreement factor blind to conflict BELOW eps_t?

The diagnostic showed roughness raising error strongly (rho ~ +0.84) while
leaving tr Sigma_V flat (rho ~ -0.09). The mollifier is the suspect: a Gaussian
of scale eps_t attenuates a latent of frequency f by exp(-2 pi^2 eps_t^2 f^2),
so at eps_t = 1/16 the top of our roughness range (f = 9) arrives with 0.2% of
its amplitude -- there is nothing left for the dispersion to measure.

If that is the cause, narrowing eps_t must restore the signal. We train one
model per bandwidth and re-run the roughness-axis diagnostic, alongside the
coverage axis as a control that should be unaffected.

Output: results_bw_sweep_seed{s}.json
"""
from __future__ import annotations
import argparse, json, math, time
import numpy as np, torch

from data_physionet import InterpolationDataset
from model import PilotModel
from train_pilot import train
from run_uq_baselines import CFG
from run_synth_diag import per_record, analyse
import synth_data as SD


def attenuation(eps, f):
    """Fraction of a frequency-f component that survives the mollifier."""
    return math.exp(-2.0 * math.pi ** 2 * eps ** 2 * f ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=120)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--eps", type=float, nargs="+", default=[1/16, 1/32, 1/64])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    tr_r, _ = SD.make_records(a.n_train, 1.0, 1.0, seed=1000 + a.seed)
    va_r, _ = SD.make_records(a.n_val, 1.0, 1.0, seed=2000 + a.seed)
    mean, std = SD.train_stats(tr_r)
    conf_r, conf_l = SD.make_records(a.n_test, 0.0, 1.0, seed=4000 + a.seed)   # roughness only
    cov_r,  cov_l  = SD.make_records(a.n_test, 1.0, 0.0, seed=5000 + a.seed)   # coverage only

    R = {"seed": a.seed, "band_low": SD.BAND_LOW, "band_high": SD.BAND_HIGH, "levels": []}
    for eps in a.eps:
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        cfg = {**CFG, "eps": eps}
        model = PilotModel(SD.N_VARS, **cfg).to(dev)
        train(model,
              InterpolationDataset(tr_r, mean, std, seed=a.seed, resample_each_epoch=True),
              InterpolationDataset(va_r, mean, std, seed=a.seed),
              a.epochs, a.bs, a.lr, dev, f"bw{a.seed}_{round(1/eps)}")
        conf = per_record(model, conf_r, mean, std, a.seed, a.bs, dev)
        cov  = per_record(model, cov_r,  mean, std, a.seed, a.bs, dev)
        lvl = {"eps_t": eps, "L_t": math.ceil(1 / eps),
               "attenuation_at_band_high": attenuation(eps, SD.BAND_HIGH),
               "attenuation_at_band_low":  attenuation(eps, SD.BAND_LOW),
               "roughness_axis": {"trSigmaV": analyse(conf, conf_l, "band", "trSigmaV")},
               "coverage_axis":  {"1/Lambda": analyse(cov,  cov_l,  "n_obs", "U")}}
        R["levels"].append(lvl)
        rr, cc = lvl["roughness_axis"]["trSigmaV"], lvl["coverage_axis"]["1/Lambda"]
        print(f"[eps=1/{lvl['L_t']}] pass@f=9 {lvl['attenuation_at_band_high']*100:5.1f}%  "
              f"| roughness fire {rr['fire_level_vs_signal']:+.3f} record {rr['record_signal_vs_mae']:+.3f} "
              f"| coverage fire {cc['fire_level_vs_signal']:+.3f} record {cc['record_signal_vs_mae']:+.3f}",
              flush=True)
    R["minutes"] = (time.time() - t0) / 60
    json.dump(R, open(f"results_bw_sweep_seed{a.seed}.json", "w"), indent=2)
    print(f"BW_SWEEP_SEED{a.seed}_DONE ({R['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
