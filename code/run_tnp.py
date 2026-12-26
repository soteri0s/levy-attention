"""Run the TNP-D probabilistic baseline under our interpolation protocol.

Per seed: train TNP-D from scratch on the same split/masking as the pilot
model, then score on its own error stream:
  MAE, CRPS, Spearman(sigma, |err|), AUSE(sigma), wall-clock, param count.

Usage:  python run_tnp.py --dataset physionet --seed 0
        python run_tnp.py --dataset ushcn    --seed 0
Output: results_tnp_{dataset}_seed{s}.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_uncertainty import evaluate_signals
from run_uq_baselines import make_data, CFG
from data_ushcn_interp import make_data_ushcn, N_VARS_USHCN
from data_physionet import VARS
from tnp_baseline import TNPD, tnp_err_and_sigma, tnp_crps


def train_tnp(model, tr, va, epochs, bs, lr, device, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    va_dl = DataLoader(va, batch_size=bs)
    best, best_state = float("inf"), None
    for ep in range(epochs):
        tr.set_epoch(ep)
        dl = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=2)
        model.train()
        tl, nb = 0.0, 0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model.loss(batch)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += loss.item(); nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = sum(model.loss({k: v.to(device) for k, v in b.items()}).item()
                     for b in va_dl) / max(len(va_dl), 1)
        if vl < best:
            best, best_state = vl, {k: v.detach().clone()
                                    for k, v in model.state_dict().items()}
        print(f"[{tag}] epoch {ep+1:3d}/{epochs}  train {tl/nb:.4f}  val {vl:.4f}"
              f"{'  *' if vl == best else ''}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["physionet", "ushcn"], default="physionet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    if args.dataset == "ushcn":
        tr, va, te, te_dl = make_data_ushcn(args.seed, args.bs)
        n_vars = N_VARS_USHCN
    else:
        tr, va, te, te_dl = make_data(args.seed, args.bs)
        n_vars = len(VARS)

    t0 = time.time()
    model = TNPD(n_vars, **{k: v for k, v in CFG.items()
                            if k in ("d_model", "enc_layers", "heads", "dropout")}
                 ).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    train_tnp(model, tr, va, args.epochs, args.bs, args.lr, device, f"tnp{args.seed}")
    train_min = (time.time() - t0) / 60

    t1 = time.time()
    err, sig = tnp_err_and_sigma(model, te_dl, device)
    infer_s = time.time() - t1
    ev = evaluate_signals({"tnp": sig}, err)["tnp"]
    crps = tnp_crps(model, te_dl, device)

    R = {"dataset": args.dataset, "seed": args.seed, "params": n_par,
         "mae": float(err.mean()), "crps": float(crps),
         "spearman": ev["spearman"], "ause": ev["ause"],
         "train_minutes": train_min, "infer_seconds": infer_s,
         "n_queries": int(err.size), "passes": 1}
    with open(f"results_tnp_{args.dataset}_seed{args.seed}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"TNP_{args.dataset.upper()}_SEED{args.seed}_DONE "
          f"mae {R['mae']:.4f} crps {R['crps']:.4f} rho {R['spearman']:.3f} "
          f"ause {R['ause']:.3f} ({train_min:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
