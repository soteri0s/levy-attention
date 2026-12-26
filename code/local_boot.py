"""CPU recompute of set-b patient trusts (sigma, trSigmaV, MC-dropout) from
wow_base2.pt + paired patient-level bootstrap CIs for the rho gaps."""
import json, time
import numpy as np, torch
from torch.utils.data import DataLoader
from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from run_crps import predict_all, fit_scale
from run_cohort import load_setb
from run_cohort_full import CFG, SEED, FRAC, BS, build_screen_packs, batches

device = "cpu"
torch.manual_seed(SEED); np.random.seed(SEED)
splits, mean, std = load_all(seed=SEED)
va = InterpolationDataset(splits["val"], mean, std, target_frac=FRAC, seed=SEED,
                          resample_each_epoch=False)
model = PilotModel(len(VARS), **CFG)
model.load_state_dict(torch.load("/home/claude/wow_base2.pt", map_location="cpu"))
model.eval(); model.dec.mode = "mean"
mu_v, y_v, sig_v = predict_all(model, DataLoader(va, batch_size=BS), device)
a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
print(f"calib a={a} b={b:.4f}", flush=True)

recs = load_setb(mean, std)
packs = build_screen_packs(recs)
print(f"set-b {len(recs)} records", flush=True)

maes, t_sig, t_trs, t_mc = [], [], [], []
t0 = time.time()
with torch.no_grad():
    for bi, batch in enumerate(batches(packs, 64, device)):
        mu, _, sig = model(batch)
        model.train()
        preds = torch.stack([model(batch)[0] for _ in range(20)])
        model.eval()
        spread = preds.std(0)
        qm = batch["q_mask"]
        for i in range(qm.shape[0]):
            m = qm[i]
            maes.append(float((mu[i][m] - batch["q_val"][i][m]).abs().mean()))
            t_sig.append(float((a * sig["sigma"][i][m] + b).mean()))
            t_trs.append(float(sig["trSigmaV"][i][m].mean()))
            t_mc.append(float(spread[i][m].mean()))
        if bi % 10 == 0:
            print(f"batch {bi} {time.time()-t0:.0f}s", flush=True)

maes, t_sig, t_trs, t_mc = map(np.array, (maes, t_sig, t_trs, t_mc))
np.savez("/home/claude/setb_local_trusts.npz", mae=maes, t_sig=t_sig,
         t_trs=t_trs, t_mc=t_mc)

from scipy.stats import spearmanr
def rho(t): return float(spearmanr(t, maes)[0])
print("point rhos: trS", round(rho(t_trs),4), "sig", round(rho(t_sig),4),
      "mc", round(rho(t_mc),4), flush=True)

rng = np.random.default_rng(0)
n = len(maes)
gaps_mc, rhos_trs = [], []
for _ in range(10000):
    idx = rng.integers(0, n, n)
    m, tt, tm = maes[idx], t_trs[idx], t_mc[idx]
    r1, r2 = spearmanr(tt, m)[0], spearmanr(tm, m)[0]
    rhos_trs.append(r1); gaps_mc.append(r1 - r2)
gaps_mc, rhos_trs = np.array(gaps_mc), np.array(rhos_trs)
out = {"rho_trs": rho(t_trs), "rho_sig": rho(t_sig), "rho_mc": rho(t_mc),
       "gap_trs_mc_mean": float(gaps_mc.mean()),
       "gap_ci": [float(np.percentile(gaps_mc, 2.5)), float(np.percentile(gaps_mc, 97.5))],
       "gap_frac_pos": float((gaps_mc > 0).mean()),
       "rho_trs_ci": [float(np.percentile(rhos_trs, 2.5)), float(np.percentile(rhos_trs, 97.5))]}
json.dump(out, open("/home/claude/results_boot.json", "w"), indent=2)
print(json.dumps(out, indent=1), flush=True)
print("BOOT_DONE")
