"""Q2 + Q3 (USHCN) + Q7 (Activity), on the benchmark pipeline. Run from t-PatchGNN/e1.

--task ushcn --seed S : train levy forecaster on USHCN (e1 recipe), then on the
  test stream compute rho for the free signals AND for data-only heuristics
  (dt_same, dt_any, count_same, windowed density), plus Lambda_q quantiles.
--task activity       : train levy forecaster on Activity (seed 1), then MC-dropout
  spread at eval-time dropout rates {0.05, 0.1, 0.2, 0.3}, rho per rate.

Output: results_defense_ushcn_seed{S}.json / results_defense_activity.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.append("..")                      # t-PatchGNN repo root (lib/)

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True, choices=["ushcn", "activity"])
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--epoch", type=int, default=1000)
parser.add_argument("--patience", type=int, default=10)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--gpu", type=str, default="0")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
if args.task == "ushcn":
    args.dataset, args.history = "ushcn", 24
else:
    args.dataset, args.history = "activity", 3000
args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args.npatch = 1
args.patch_size = args.history
args.stride = args.history

import lib.utils as utils
from lib.parse_datasets import parse_datasets
from lib.evaluation import compute_all_losses, evaluation
from levy_forecaster import Forecaster
from eval_uncertainty import evaluate_signals

EPS_FRAC = 1.0 / 16.0


def train_model():
    utils.setup_seed(args.seed)
    data_obj = parse_datasets(args, patch_ts=False)
    model = Forecaster(data_obj["input_dim"], variant="levy").to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val, best_state, bad = float("inf"), None, 0
    for itr in range(args.epoch):
        model.train()
        for _ in range(data_obj["n_train_batches"]):
            opt.zero_grad()
            bd = utils.get_next_batch(data_obj["train_dataloader"])
            res = compute_all_losses(model, bd)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = evaluation(model, data_obj["val_dataloader"], data_obj["n_val_batches"])
        if val["mse"] < best_val:
            best_val, bad, best_state = val["mse"], 0, \
                {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, data_obj


@torch.no_grad()
def stream(model, data_obj, mc_rates=(), max_batches=50):
    """errors + signals + heuristics + optional MC spreads at given rates."""
    sigs, errs = {}, []
    heur = {"dt_same": [], "dt_any": [], "cnt_same_neg": [], "dens_win_neg": []}
    mc = {r: [] for r in mc_rates}
    n_b = min(data_obj["n_test_batches"], max_batches)
    for _ in range(n_b):
        bd = utils.get_next_batch(data_obj["test_dataloader"])
        model.eval()
        pred = model.forecasting(bd["tp_to_predict"], bd["observed_data"],
                                 bd["observed_tp"], bd["observed_mask"])
        m = bd["mask_predicted_data"].bool()
        errs.append((pred - bd["data_to_predict"]).abs()[m].cpu().numpy())
        for k, v in model.last_sig.items():
            sigs.setdefault(k, []).append(v[m].cpu().numpy())
        # data-only heuristics on the same masked queries
        ot = bd["observed_tp"].cpu().numpy()
        om = bd["observed_mask"].cpu().numpy() > 0
        tp = bd["tp_to_predict"].cpu().numpy()
        mm = m.cpu().numpy()
        B, Lp, D = mm.shape
        for i in range(B):
            t_all = ot[i][om[i].any(axis=1)]
            rng = max(float(ot[i].max() - ot[i].min()), 1e-9)
            win = rng * EPS_FRAC
            for j in range(Lp):
                for d in range(D):
                    if not mm[i, j, d]:
                        continue
                    t = tp[i, j]
                    same = ot[i][om[i][:, d]]
                    d_same = float(np.abs(same - t).min()) if len(same) else rng
                    d_any = float(np.abs(t_all - t).min()) if len(t_all) else rng
                    heur["dt_same"].append(d_same)
                    heur["dt_any"].append(d_any)
                    heur["cnt_same_neg"].append(-float(len(same)))
                    heur["dens_win_neg"].append(-float((np.abs(same - t) <= win).sum()))
        for r in mc_rates:
            for mod in model.modules():
                if isinstance(mod, nn.Dropout):
                    mod.p = r
                if isinstance(mod, nn.MultiheadAttention):
                    mod.dropout = r
            model.train()
            preds = torch.stack([
                model.forecasting(bd["tp_to_predict"], bd["observed_data"],
                                  bd["observed_tp"], bd["observed_mask"])
                for _ in range(20)])
            model.eval()
            mc[r].append(preds.std(0)[m].cpu().numpy())
    err = np.concatenate(errs)
    out = {k: np.concatenate(v) for k, v in sigs.items()}
    H = {k: np.asarray(v) for k, v in heur.items()}
    MC = {r: np.concatenate(v) for r, v in mc.items()}
    return err, out, H, MC


def main():
    t0 = time.time()
    model, data_obj = train_model()
    if args.task == "ushcn":
        err, sigs, H, _ = stream(model, data_obj)
        signals = {"sigma_hat": sigs["sigma"], "trSigmaV": sigs["trSigmaV"],
                   "1/Lambda": sigs["U"], **H}
        ev = evaluate_signals(signals, err)
        R = {"seed": args.seed,
             "rho": {k: v["spearman"] for k, v in ev.items() if not k.startswith("_")}}
        lam = 1.0 / np.maximum(sigs["U"], 1e-12)
        R["lambda_quantiles"] = {q: float(np.quantile(lam, q))
                                 for q in (0.0, 0.01, 0.05, 0.5)}
        R["frac_lambda_lt_2"] = float((lam < 2.0).mean())
        R["minutes"] = (time.time() - t0) / 60
        with open(f"results_defense_ushcn_seed{args.seed}.json", "w") as f:
            json.dump(R, f, indent=2)
        print(f"DEFUSHCN_SEED{args.seed}_DONE", json.dumps(R["rho"]), flush=True)
    else:
        rates = (0.05, 0.1, 0.2, 0.3)
        err, sigs, H, MC = stream(model, data_obj, mc_rates=rates)
        ev = evaluate_signals({f"mc_p{r}": MC[r] for r in rates}, err)
        R = {"seed": args.seed,
             "rho_by_rate": {str(r): ev[f"mc_p{r}"]["spearman"] for r in rates},
             "rho_trSigmaV": evaluate_signals({"t": sigs["trSigmaV"]}, err)["t"]["spearman"],
             "minutes": (time.time() - t0) / 60}
        with open("results_defense_activity.json", "w") as f:
            json.dump(R, f, indent=2)
        print("DEFACT_DONE", json.dumps(R["rho_by_rate"]), flush=True)


if __name__ == "__main__":
    main()
