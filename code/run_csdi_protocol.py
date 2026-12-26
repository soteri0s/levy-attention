"""Same-protocol CSDI showdown: evaluate the Levy pilot model under CSDI's OWN
PhysioNet-2012 imputation protocol (Tashiro et al., 2021).

Everything protocol-relevant is THEIRS, imported unmodified from their repo:
  dataset_physio.get_dataloader   hourly 48x35 grid, per-record gt_mask hiding
                                  `missing_ratio` of observed points, 5-fold
                                  splits (nfold 0-4, seed), global z-normalisation
  utils.quantile_loss, utils.calc_denominator
                                  their normalised quantile-CRPS ingredients
CRPS is computed exactly as their calc_quantile_CRPS (19 quantiles, scaler=1),
except the quantiles of our Gaussian predictive are written in closed form
(mu + s * z_tau) instead of being estimated from 100 diffusion samples.

Per (missing_ratio, fold): train our model on their train split (self-masked
targets, resampled each epoch), fit the scale s = a*sighat + b on their valid
split by minimising THEIR CRPS, evaluate on their test split.

Usage: python run_csdi_protocol.py --ratio 0.1 --folds 0 1 2 3 4
Output: results_csdi_protocol.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath("csdi"))          # their repo, unmodified
from dataset_physio import get_dataloader            # noqa: E402
from utils import quantile_loss, calc_denominator    # noqa: E402

from model import PilotModel                          # ours
from scipy.stats import norm

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
N_VARS = 35
N_MAX, M_MAX = 1024, 640
QUANTILES = np.arange(0.05, 1.0, 0.05)
Z = norm.ppf(QUANTILES)                               # closed-form Gaussian quantiles


def to_tokens(ov, om, gm, rng=None, frac=None, device="cpu"):
    """One CSDI record (48,35 arrays) -> our token batch (1, .).

    Context/target split: if rng is given (training), hide `frac` of the
    OBSERVED points at random; else context = gt_mask, targets = observed - gt.
    """
    t_grid = (np.arange(48, dtype=np.float32) / 47.0)[:, None].repeat(N_VARS, 1)
    v_grid = np.arange(N_VARS)[None, :].repeat(48, 0)
    obs = om.astype(bool)
    if rng is not None:
        flat = np.where(obs.reshape(-1))[0]
        k = max(1, int(len(flat) * frac))
        hide = rng.choice(flat, k, replace=False)
        cond = obs.reshape(-1).copy(); cond[hide] = False
        cond = cond.reshape(obs.shape)
    else:
        cond = gm.astype(bool)
    tgt = obs & ~cond

    def pack(sel, size):
        tt = t_grid[sel][:size]; vv = v_grid[sel][:size]; xx = ov[sel][:size]
        n = len(tt)
        pad = lambda a, dt: np.concatenate([a.astype(dt), np.zeros(size - n, dt)])
        return pad(tt, np.float32), pad(vv, np.int64), pad(xx, np.float32), \
            np.concatenate([np.ones(n, bool), np.zeros(size - n, bool)])

    ot, ovv, ox, omk = pack(cond, N_MAX)
    qt, qv, qx, qmk = pack(tgt, M_MAX)
    b = {"obs_time": ot, "obs_var": ovv, "obs_val": ox, "obs_mask": omk,
         "q_time": qt, "q_var": qv, "q_val": qx, "q_mask": qmk}
    return {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in b.items()}


MERGE = 32


def batchify(loader, rng=None, frac=None, device="cpu"):
    """Yield merged token batches of up to MERGE records."""
    buf = []
    for s in loader:
        B = s["observed_data"].shape[0]
        for i in range(B):
            buf.append(to_tokens(s["observed_data"][i].numpy(),
                                 s["observed_mask"][i].numpy(),
                                 s["gt_mask"][i].numpy(),
                                 rng=rng, frac=frac, device=device))
            if len(buf) == MERGE:
                yield {k: torch.cat([b[k] for b in buf]) for k in buf[0]}
                buf = []
    if buf:
        yield {k: torch.cat([b[k] for b in buf]) for k in buf[0]}


@torch.no_grad()
def collect(model, loader, device):
    model.eval(); model.dec.mode = "mean"
    mus, ys, sigs = [], [], []
    for batch in batchify(loader, device=device):
        mu, _, sig = model(batch)
        m = batch["q_mask"]
        mus.append(mu[m].cpu().numpy()); ys.append(batch["q_val"][m].cpu().numpy())
        sigs.append(sig["sigma"][m].cpu().numpy())
    return np.concatenate(mus), np.concatenate(ys), np.concatenate(sigs)


def their_crps(y, mu, s):
    """calc_quantile_CRPS with scaler=1, closed-form Gaussian quantiles."""
    target = torch.from_numpy(y); ev = torch.ones_like(target)
    denom = calc_denominator(target, ev)
    total = 0.0
    for q, z in zip(QUANTILES, Z):
        q_pred = torch.from_numpy(mu + s * z)
        total += quantile_loss(target, q_pred, q, ev) / denom
    return float(total) / len(QUANTILES)


def fit_ab(y, mu, sig):
    base = np.abs(y - mu).std()
    best = (0.0, base, np.inf)
    for a in np.linspace(0.0, 12.0, 25):
        for b in np.linspace(0.05, 1.5, 15) * base:
            c = their_crps(y, mu, a * sig + b)
            if c < best[2]:
                best = (float(a), float(b), c)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.1)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=1)     # their default
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--merge", type=int, default=32)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    global MERGE
    MERGE = args.merge
    out_file = f"results_csdi_protocol_r{int(args.ratio*100)}.json"
    R = {"config": vars(args)}
    t0 = time.time()

    for fold in args.folds:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        tr_l, va_l, te_l = get_dataloader(seed=args.seed, nfold=fold,
                                          batch_size=16, missing_ratio=args.ratio)
        model = PilotModel(N_VARS, **CFG).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_val, best_state = np.inf, None
        rng = np.random.RandomState(1000 + fold)
        for ep in range(args.epochs):
            model.train()
            for batch in batchify(tr_l, rng=rng, frac=args.ratio, device=device):
                opt.zero_grad()
                mu, _, _ = model(batch)
                m = batch["q_mask"]
                loss = ((mu - batch["q_val"]) ** 2 * m).sum() / m.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            mu_v, y_v, _ = collect(model, va_l, device)
            vmae = np.abs(mu_v - y_v).mean()
            if vmae < best_val:
                best_val = vmae
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep % 10 == 0:
                print(f"[r{args.ratio} f{fold}] ep {ep} val mae {vmae:.4f}", flush=True)
        model.load_state_dict(best_state)

        mu_v, y_v, sig_v = collect(model, va_l, device)
        a, b, _ = fit_ab(y_v, mu_v, sig_v)
        mu_t, y_t, sig_t = collect(model, te_l, device)
        crps = their_crps(y_t, mu_t, a * sig_t + b)
        mae = float(np.abs(mu_t - y_t).mean())
        rmse = float(np.sqrt(((mu_t - y_t) ** 2).mean()))
        R[f"fold{fold}"] = {"crps": crps, "mae": mae, "rmse": rmse,
                            "scale": [a, b], "n_targets": int(len(y_t))}
        print(f"[r{args.ratio} fold {fold}] CRPS {crps:.4f}  MAE {mae:.4f}", flush=True)
        with open(out_file, "w") as f:
            json.dump(R, f, indent=2)

    cr = [R[f"fold{f}"]["crps"] for f in args.folds]
    R["crps_mean"] = float(np.mean(cr)); R["crps_std"] = float(np.std(cr, ddof=1)) if len(cr) > 1 else 0.0
    R["minutes"] = (time.time() - t0) / 60
    with open(out_file, "w") as f:
        json.dump(R, f, indent=2)
    print(f"RATIO {args.ratio}: CRPS {R['crps_mean']:.4f} ± {R['crps_std']:.4f} "
          f"({R['minutes']:.1f} min)  CSDI_DONE", flush=True)


if __name__ == "__main__":
    main()
