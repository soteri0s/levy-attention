"""beta-NLL head (Seitzer et al. 2022), beta=0.5: per-point loss sigma^{2*beta} * NLL
with stop-gradient on the weight. Same recipe/seeds as the stdfill NLL head.

dMAE is computed against the stdfill base point models (same seed, same recipe;
their test MAEs are read from results_stdfill_seed{s}.json if present, else the
hardcoded stdfill values are used).

Output: results_betanll_seed{s}.json
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
import torch

from data_physionet import VARS
from model import PilotModel
from train_pilot import train
from eval_uncertainty import evaluate_signals
from run_uq_baselines import make_data, head_signal_and_err, CFG

STDFILL_BASE = {0: 0.3074, 1: 0.3191, 2: 0.3241, 3: 0.3190, 4: 0.3212}


class BetaNLLModel(PilotModel):
    BETA = 0.5

    def loss(self, batch, der_lambda: float = 0.01):
        assert self.head_mode == "nll"
        mu, aux, _ = self(batch)
        m = batch["q_mask"]
        y = batch["q_val"]
        logv = aux
        nll = 0.5 * (logv + (mu - y) ** 2 / logv.exp())
        w = (self.BETA * logv).exp().detach()
        return (nll * w * m).sum() / m.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr, va, te, te_dl = make_data(args.seed, args.bs)
    t0 = time.time()

    m = BetaNLLModel(len(VARS), **{**CFG, "head_mode": "nll"}).to(device)
    train(m, tr, va, args.epochs, args.bs, args.lr, device, f"bnll{args.seed}")
    e_h, s_h = head_signal_and_err(m, te_dl, device)
    ev = evaluate_signals({"betanll": s_h}, e_h)["betanll"]

    base = STDFILL_BASE[args.seed]
    fn = f"results_stdfill_seed{args.seed}.json"
    if os.path.exists(fn):
        base = json.load(open(fn))["base_test_mae"]
    R = {"seed": args.seed, "mae": float(e_h.mean()), "base_mae": base,
         "dmae_pct": (float(e_h.mean()) - base) / base * 100,
         "spearman": ev["spearman"], "ause": ev["ause"],
         "minutes": (time.time() - t0) / 60}
    with open(f"results_betanll_seed{args.seed}.json", "w") as f:
        json.dump(R, f, indent=2)
    print(f"BETANLL_SEED{args.seed}_DONE rho {ev['spearman']:.3f} ause {ev['ause']:.3f} "
          f"dMAE {R['dmae_pct']:+.1f}% ({R['minutes']:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
