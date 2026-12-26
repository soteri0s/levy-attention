"""H1: THE missing control — softmax attention-weighted value dispersion.

The paper's best free signal trSigmaV has a one-line softmax analogue
  vdisp = sum_i alpha_i ||v_i||^2 - ||sum_i alpha_i v_i||^2
computable from the matched softmax CONTROL model with no Poisson machinery.
If it matches trSigmaV, the mechanism does not earn its best results.

Runs:
 (a) 5 seeds of the softmax control on PhysioNet interpolation (30% masking,
     tab:unc_interp protocol): rho/AUSE for vdisp, partition, entropy on the
     control's own errors; test MAE per seed.
 (b) set-b cohort screening with the seed-0 control: patient-level trust from
     vdisp (and partition/entropy), on the control's own error stream.

Output: results_h1.json
"""
from __future__ import annotations
import json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from train_pilot import train
from eval_uncertainty import evaluate_signals
from run_cohort import load_setb, analyse
from run_cohort_full import build_screen_packs, batches

CFG = dict(dim=128, enc_layers=3, heads=4, variant="softmax")
FRAC, EPOCHS, BS, LR = 0.3, 60, 64, 3e-4


@torch.no_grad()
def collect_light(model, dl, device):
    model.eval()
    errs, sigs = [], {}
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, _, sig = model(batch)
        m = batch["q_mask"]
        errs.append((mu - batch["q_val"]).abs()[m].cpu().numpy())
        for k, v in sig.items():
            sigs.setdefault(k, []).append(v[m].cpu().numpy())
    return np.concatenate(errs), {k: np.concatenate(v) for k, v in sigs.items()}


def main():
    device = "cuda"
    R = {"seeds": {}}
    model0 = None
    for seed in range(5):
        torch.manual_seed(seed); np.random.seed(seed)
        splits, mean, std = load_all(seed=seed)
        mk = lambda recs, res: InterpolationDataset(recs, mean, std, target_frac=FRAC,
                                                    seed=seed, resample_each_epoch=res)
        tr, va, te = mk(splits["train"], True), mk(splits["val"], False), mk(splits["test"], False)
        model = PilotModel(len(VARS), **CFG).to(device)
        t0 = time.time()
        train(model, tr, va, EPOCHS, BS, LR, device, f"h1s{seed}")
        err, sigs = collect_light(model, DataLoader(te, batch_size=BS), device)
        ev = evaluate_signals(sigs, err)
        R["seeds"][seed] = {"mae": float(err.mean()),
                            "minutes": (time.time() - t0) / 60,
                            **{k: {"spearman": v["spearman"], "ause": v["ause"]}
                               for k, v in ev.items() if not k.startswith("_")}}
        print(f"[h1 s{seed}] mae {err.mean():.4f} "
              + " ".join(f"{k}: rho {v['spearman']:.3f} ause {v['ause']:.3f}"
                         for k, v in ev.items() if not k.startswith('_')), flush=True)
        if seed == 0:
            model0 = model
            torch.save(model.state_dict(), "softmax_ctrl_s0.pt")
            mean0, std0 = mean, std

    # 5-seed means
    keys = [k for k in R["seeds"][0] if k not in ("mae", "minutes")]
    R["mean"] = {k: {m: float(np.mean([R["seeds"][s][k][m] for s in range(5)]))
                     for m in ("spearman", "ause")} for k in keys}
    R["mean"]["mae"] = float(np.mean([R["seeds"][s]["mae"] for s in range(5)]))
    print("5-seed means:", json.dumps(R["mean"], indent=1), flush=True)

    # (b) cohort screening with seed-0 control, its own error stream
    recs = load_setb(mean0, std0)
    packs = build_screen_packs(recs)
    model0.eval()
    maes, trusts = [], {k: [] for k in ("vdisp", "partition", "entropy")}
    with torch.no_grad():
        for batch in batches(packs, 64, device):
            mu, _, sig = model0(batch)
            qm = batch["q_mask"]
            for i in range(qm.shape[0]):
                m = qm[i]
                maes.append(float((mu[i][m] - batch["q_val"][i][m]).abs().mean()))
                for k in trusts:
                    trusts[k].append(float(sig[k][i][m].mean()))
    maes = np.array(maes)
    R["cohort"] = {"cohort_mae": float(maes.mean())}
    for k, tr_ in trusts.items():
        s, _, _ = analyse(maes, np.array(tr_))
        R["cohort"][k] = s
        print(f"cohort {k}: {json.dumps(s)}", flush=True)

    with open("results_h1.json", "w") as f:
        json.dump(R, f, indent=2)
    print("H1_DONE")


if __name__ == "__main__":
    main()
