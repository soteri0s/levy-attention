"""W3: the full interpolation baseline suite on a SECOND dataset, sparse USHCN.
Mirrors tab:unc_interp's single 5-seed protocol. Per seed:

  base levy point model -> free signals + K-draw(8) + MC dropout(20)
  DDU GMM, post-hoc variance head, last-layer Laplace (all on the same model)
  data-only heuristics on the same test stream
  Gaussian-NLL head and beta-NLL head (own errors, dMAE vs base)
  5-member deep ensemble (own averaged errors)

Output: results_ushcn_suite_seed{s}.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch

from model import PilotModel
from train_pilot import train, collect
from eval_uncertainty import evaluate_signals
from run_uq_baselines import ddu_signal, head_signal_and_err, preds_and_err, CFG
from run_stdfill import posthoc, heuristics_stream
from run_laplace import phis_and_targets
from run_betanll import BetaNLLModel
from data_ushcn_interp import make_data_ushcn, N_VARS_USHCN


def laplace_signal(base, tr, va, te_dl, device, bs):
    tr.set_epoch(0)
    Ptr, Ytr, MUtr = phis_and_targets(base, tr, device, bs)
    Pva, Yva, MUva = phis_and_targets(base, va, device, bs)
    Pte, _, _ = phis_and_targets(base, te_dl, device, is_dl=True)
    res = Ytr - MUtr
    s2 = float(np.maximum(res.var(), 1e-6))
    G = (Ptr.T @ Ptr) / s2
    best = (None, np.inf, None)
    for tau in np.logspace(-3, 4, 15):
        L = np.linalg.cholesky(G + tau * np.eye(G.shape[0]))
        W = np.linalg.solve(L, Pva.T)
        pvar = s2 + (W ** 2).sum(0)
        nll = float(0.5 * (np.log(2 * np.pi * pvar) + (Yva - MUva) ** 2 / pvar).mean())
        if nll < best[1]:
            best = (float(tau), nll, L)
    _, _, L = best
    W = np.linalg.solve(L, Pte.T)
    return np.sqrt(s2 + (W ** 2).sum(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ens", type=int, default=5)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr, va, te, te_dl = make_data_ushcn(args.seed, args.bs)
    t0 = time.time()
    R = {"seed": args.seed}

    base = PilotModel(N_VARS_USHCN, **CFG).to(device)
    train(base, tr, va, args.epochs, args.bs, args.lr, device, f"u{args.seed}")
    err, sig = collect(base, te_dl, device)
    R["base_test_mae"] = float(err.mean())
    signals = {"sigma_hat": sig["sigma"], "trSigmaV": sig["trSigmaV"],
               "1/Lambda": sig["U"], "k_draw": sig["k_draw_spread"],
               "mc_dropout": sig["mc_dropout"]}
    signals["ddu"] = ddu_signal(base, tr, te_dl, device, args.bs)
    signals["posthoc"] = posthoc(base, tr, te_dl, device, args.bs)
    signals["laplace"] = laplace_signal(base, tr, va, te_dl, device, args.bs)
    signals.update(heuristics_stream(te_dl, device))
    ev = evaluate_signals(signals, err)
    R["shared"] = {k: {"spearman": v["spearman"], "ause": v["ause"]}
                   for k, v in ev.items() if not k.startswith("_")}
    lam = 1.0 / np.maximum(sig["U"], 1e-12)
    R["lambda_quantiles"] = {q: float(np.quantile(lam, q)) for q in (0.0, 0.01, 0.05, 0.5)}
    print(f"[u{args.seed}] shared done {time.time()-t0:.0f}s", flush=True)

    for name, cls, mode in [("nll", PilotModel, "nll"), ("betanll", BetaNLLModel, "nll")]:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        m = cls(N_VARS_USHCN, **{**CFG, "head_mode": mode}).to(device)
        train(m, tr, va, args.epochs, args.bs, args.lr, device, f"{name}u{args.seed}")
        e_h, s_h = head_signal_and_err(m, te_dl, device)
        evh = evaluate_signals({name: s_h}, e_h)[name]
        R[name] = {"mae": float(e_h.mean()),
                   "dmae_pct": (float(e_h.mean()) - R["base_test_mae"]) / R["base_test_mae"] * 100,
                   "spearman": evh["spearman"], "ause": evh["ause"]}
        print(f"[u{args.seed}] {name} done", flush=True)

    preds = []
    for k in range(args.ens):
        torch.manual_seed(1000 * args.seed + 100 + k)
        np.random.seed(1000 * args.seed + 100 + k)
        m = PilotModel(N_VARS_USHCN, **CFG).to(device)
        train(m, tr, va, args.epochs, args.bs, args.lr, device, f"eu{args.seed}.{k}")
        p, y = preds_and_err(m, te_dl, device)
        preds.append(p)
    P = np.stack(preds)
    ens_err = np.abs(P.mean(0) - y)
    eve = evaluate_signals({"ens": P.std(0)}, ens_err)["ens"]
    R["ensemble"] = {"mae": float(ens_err.mean()),
                     "dmae_pct": (float(ens_err.mean()) - R["base_test_mae"]) / R["base_test_mae"] * 100,
                     "spearman": eve["spearman"], "ause": eve["ause"]}
    R["minutes"] = (time.time() - t0) / 60
    with open(f"results_ushcn_suite_seed{args.seed}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"USUITE_SEED{args.seed}_DONE ({R['minutes']:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
