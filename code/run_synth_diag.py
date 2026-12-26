"""Diagnostic: does tr Sigma_V FIRE on conflict but fail to RANK it?

The sweep showed rho(tr Sigma_V) falling, not rising, along the conflict axis.
Two hypotheses:
  (H1) the mechanism does not fire  -- roughness does not raise tr Sigma_V at all;
  (H2) it fires but the error it predicts is realised per query, so it orders
       records well and individual queries inside an equally-rough record badly.

We separate them by aggregating. For each test record r we take the mean of the
signal and the mean |error| over its queries, then measure:

  fire      corr(level_r, signal_r)     does the knob move the signal?
  hardness  corr(level_r, mae_r)        does the knob move the error?
  record    corr(signal_r, mae_r)       can the signal order RECORDS?
  query     mean_r rho(signal, |err|)   can it order QUERIES inside one record?

Two test sets isolate one knob each; coverage/Lambda is the positive control.
Output: results_synth_diag_seed{s}.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np, torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanr

from data_physionet import InterpolationDataset
from model import PilotModel
from train_pilot import train
from run_uq_baselines import CFG
import synth_data as SD


@torch.no_grad()
def per_record(model, recs, mean, std, seed, bs, device):
    """-> list of dicts, one per record: mean signal values and mean |error|."""
    model.eval(); out = []
    for i in range(len(recs)):
        ds = InterpolationDataset([recs[i]], mean, std, seed=seed, resample_each_epoch=False)
        for batch in DataLoader(ds, batch_size=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            mu, _, sig = model(batch)
            m = batch["q_mask"]
            err = (mu - batch["q_val"]).abs()[m].cpu().numpy()
            if err.size < 5: out.append(None); continue
            out.append({"err": err,
                        "trSigmaV": sig["trSigmaV"][m].cpu().numpy(),
                        "U": sig["U"][m].cpu().numpy(),
                        "sigma": sig["sigma"][m].cpu().numpy()})
    return out


def analyse(per, levels, level_key, signal_key):
    keep = [(p, l) for p, l in zip(per, levels) if p is not None]
    lev = np.array([l[level_key] for _, l in keep])
    sig = np.array([p[signal_key].mean() for p, _ in keep])
    mae = np.array([p["err"].mean() for p, _ in keep])
    within = [spearmanr(p[signal_key], p["err"]).statistic for p, _ in keep]
    within = [w for w in within if np.isfinite(w)]
    pooled_s = np.concatenate([p[signal_key] for p, _ in keep])
    pooled_e = np.concatenate([p["err"] for p, _ in keep])
    return {"fire_level_vs_signal":  float(spearmanr(lev, sig).statistic),
            "hardness_level_vs_mae": float(spearmanr(lev, mae).statistic),
            "record_signal_vs_mae":  float(spearmanr(sig, mae).statistic),
            "query_within_record":   float(np.mean(within)),
            "query_pooled":          float(spearmanr(pooled_s, pooled_e).statistic),
            "n_records": len(keep)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=120)
    ap.add_argument("--n-test", type=int, default=300)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()

    tr_r, _ = SD.make_records(a.n_train, 1.0, 1.0, seed=1000 + a.seed)
    va_r, _ = SD.make_records(a.n_val, 1.0, 1.0, seed=2000 + a.seed)
    mean, std = SD.train_stats(tr_r)
    model = PilotModel(SD.N_VARS, **CFG).to(dev)
    train(model, InterpolationDataset(tr_r, mean, std, seed=a.seed, resample_each_epoch=True),
          InterpolationDataset(va_r, mean, std, seed=a.seed), a.epochs, a.bs, a.lr, dev, f"dg{a.seed}")

    R = {"seed": a.seed}
    # conflict isolated: coverage fixed, roughness varying
    recs, lev = SD.make_records(a.n_test, 0.0, 1.0, seed=4000 + a.seed)
    per = per_record(model, recs, mean, std, a.seed, a.bs, dev)
    R["conflict_axis"] = {"trSigmaV": analyse(per, lev, "band", "trSigmaV"),
                          "1/Lambda": analyse(per, lev, "band", "U")}
    # coverage isolated: roughness fixed, density varying  (positive control)
    recs, lev = SD.make_records(a.n_test, 1.0, 0.0, seed=5000 + a.seed)
    per = per_record(model, recs, mean, std, a.seed, a.bs, dev)
    R["coverage_axis"] = {"1/Lambda": analyse(per, lev, "n_obs", "U"),
                          "trSigmaV": analyse(per, lev, "n_obs", "trSigmaV")}
    R["minutes"] = (time.time() - t0) / 60
    json.dump(R, open(f"results_synth_diag_seed{a.seed}.json", "w"), indent=2)
    print(f"DIAG_SEED{a.seed}_DONE ({R['minutes']:.1f} min)", flush=True)
    for ax in ("conflict_axis", "coverage_axis"):
        for s, v in R[ax].items():
            print(f"  {ax:14s} {s:9s} fire={v['fire_level_vs_signal']:+.3f} "
                  f"hard={v['hardness_level_vs_mae']:+.3f} "
                  f"record={v['record_signal_vs_mae']:+.3f} "
                  f"within={v['query_within_record']:+.3f} pooled={v['query_pooled']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
