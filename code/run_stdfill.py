"""Fill every missing std in tab:unc_interp with real measurements: 5 seeds of
DDU, post-hoc head, NLL head, quantile head, deep ensemble, and heuristics
(the free-signal rows are re-measured too, as the shared error stream).

Per seed s in {0..4}:
  base levy point model -> free signals + MC(20) + K-draw(8) on its test stream
  DDU GMM on its features; post-hoc variance head on its frozen features
  heuristics on the same test stream (data-only)
  Gaussian-NLL head model (own errors, dMAE vs base)
  quantile head model (own errors, dMAE)  [measured for completeness]
  5-member deep ensemble (own averaged errors, dMAE)

Output: results_stdfill_seed{s}.json  (~26 min/seed on a 3090)
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_physionet import VARS
from model import PilotModel
from train_pilot import train, collect
from eval_uncertainty import evaluate_signals
from run_uq_baselines import make_data, ddu_signal, head_signal_and_err, preds_and_err, CFG

EPS_WIN = 1.0 / 16.0


@torch.no_grad()
def heuristics_stream(te_dl, device):
    heur = {"dt_same": [], "dt_any": [], "cnt_same_neg": [], "dens_win_neg": []}
    for batch in te_dl:
        ot = batch["obs_time"].numpy(); ov = batch["obs_var"].numpy()
        om = batch["obs_mask"].numpy().astype(bool)
        qt = batch["q_time"].numpy(); qv = batch["q_var"].numpy()
        qmk = batch["q_mask"].numpy().astype(bool)
        for i in range(ot.shape[0]):
            o_t, o_v = ot[i][om[i]], ov[i][om[i]]
            for j in np.where(qmk[i])[0]:
                t, v = qt[i, j], qv[i, j]
                same = o_t[o_v == v]
                d_same = np.abs(same - t).min() if len(same) else 1.0
                d_any = np.abs(o_t - t).min() if len(o_t) else 1.0
                heur["dt_same"].append(d_same)
                heur["dt_any"].append(d_any)
                heur["cnt_same_neg"].append(-float(len(same)))
                heur["dens_win_neg"].append(-float((np.abs(same - t) <= EPS_WIN).sum()))
    return {k: np.asarray(v) for k, v in heur.items()}


def posthoc(model, tr, te_dl, device, bs, epochs=20, lr=1e-3):
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        tr.set_epoch(ep)
        for batch in DataLoader(tr, batch_size=bs, shuffle=True, num_workers=2):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                mu, _, _ = model(batch)
                feat = model.last_features
            logv = head(feat).squeeze(-1).clamp(-8, 6)
            m = batch["q_mask"]
            nll = 0.5 * (logv + (mu - batch["q_val"]) ** 2 / logv.exp())
            loss = (nll * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    ss = []
    with torch.no_grad():
        for batch in te_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(batch)
            s = (0.5 * head(model.last_features).squeeze(-1).clamp(-8, 6)).exp()
            ss.append(s[batch["q_mask"]].cpu().numpy())
    for p in model.parameters():
        p.requires_grad_(True)
    return np.concatenate(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ens", type=int, default=5)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr, va, te, te_dl = make_data(args.seed, args.bs)
    t0 = time.time()
    R = {"seed": args.seed}

    base = PilotModel(len(VARS), **CFG).to(device)
    train(base, tr, va, args.epochs, args.bs, args.lr, device, f"b{args.seed}")
    err, sig = collect(base, te_dl, device)
    R["base_test_mae"] = float(err.mean())
    signals = {"sigma_hat": sig["sigma"], "trSigmaV": sig["trSigmaV"],
               "1/Lambda": sig["U"], "k_draw": sig["k_draw_spread"],
               "mc_dropout": sig["mc_dropout"]}
    signals["ddu"] = ddu_signal(base, tr, te_dl, device, args.bs)
    signals["posthoc"] = posthoc(base, tr, te_dl, device, args.bs)
    signals.update(heuristics_stream(te_dl, device))
    ev = evaluate_signals(signals, err)
    R["shared"] = {k: {"spearman": v["spearman"], "ause": v["ause"]}
                   for k, v in ev.items() if not k.startswith("_")}
    print(f"[s{args.seed}] shared done {time.time()-t0:.0f}s", flush=True)

    for mode in ("nll", "quantile"):
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        m = PilotModel(len(VARS), **{**CFG, "head_mode": mode}).to(device)
        train(m, tr, va, args.epochs, args.bs, args.lr, device, f"{mode}{args.seed}")
        e_h, s_h = head_signal_and_err(m, te_dl, device)
        evh = evaluate_signals({mode: s_h}, e_h)[mode]
        R[mode] = {"mae": float(e_h.mean()),
                   "spearman": evh["spearman"], "ause": evh["ause"]}
        print(f"[s{args.seed}] {mode} done", flush=True)

    preds = []
    for k in range(args.ens):
        torch.manual_seed(1000 * args.seed + 100 + k)
        np.random.seed(1000 * args.seed + 100 + k)
        m = PilotModel(len(VARS), **CFG).to(device)
        train(m, tr, va, args.epochs, args.bs, args.lr, device, f"e{args.seed}.{k}")
        p, y = preds_and_err(m, te_dl, device)
        preds.append(p)
    P = np.stack(preds)
    ens_err = np.abs(P.mean(0) - y)
    eve = evaluate_signals({"ens": P.std(0)}, ens_err)["ens"]
    R["ensemble"] = {"mae": float(ens_err.mean()),
                     "spearman": eve["spearman"], "ause": eve["ause"]}
    R["minutes"] = (time.time() - t0) / 60
    with open(f"results_stdfill_seed{args.seed}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"STDFILL_SEED{args.seed}_DONE ({R['minutes']:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
