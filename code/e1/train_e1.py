"""E1: accuracy anchoring on the t-PatchGNN benchmark, EXACT protocol.

Run from t-PatchGNN/e1/ so that `..` is the repo root (lib/, data/), exactly
like their own run_models.py runs from t-PatchGNN/tPatchGNN/.

Everything protocol-relevant is THEIRS, imported unmodified:
  lib.parse_datasets.parse_datasets  (splits, [0,1] min-max norm, collate)
  lib.evaluation.compute_all_losses  (training loss = masked MSE)
  lib.evaluation.evaluation          (per-variable-then-average test metric)
Ours is only the model behind the `forecasting` API + the uncertainty pass.

Usage (mirrors their scripts/run_all.sh settings):
  python train_e1.py --dataset physionet --history 24  --batch_size 32  --model levy
  python train_e1.py --dataset activity  --history 3000 --batch_size 32 --model levy
  python train_e1.py --dataset ushcn     --history 24  --batch_size 192 --model levy
  (--model softmax for the matched control)
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.append("..")
import lib.utils as utils
from lib.parse_datasets import parse_datasets
from lib.evaluation import compute_all_losses, evaluation

from levy_forecaster import Forecaster
from eval_uncertainty import evaluate_signals, format_table

parser = argparse.ArgumentParser("E1 IMTS forecasting, t-PatchGNN protocol")
# --- their protocol args (names & defaults matched to run_models.py) ---
parser.add_argument("--dataset", type=str, default="physionet",
                    choices=["physionet", "activity", "ushcn"])
parser.add_argument("--history", type=int, default=24)
parser.add_argument("-n", type=int, default=int(1e8))
parser.add_argument("--quantization", type=float, default=0.0)
parser.add_argument("-b", "--batch_size", type=int, default=32)
parser.add_argument("--epoch", type=int, default=1000)
parser.add_argument("--patience", type=int, default=10)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--gpu", type=str, default="0")
# --- ours ---
parser.add_argument("--model", type=str, default="levy", choices=["levy", "softmax", "ncde"])
parser.add_argument("--dim", type=int, default=128)
parser.add_argument("--enc-layers", type=int, default=3)
parser.add_argument("--heads", type=int, default=4)
parser.add_argument("--eps", type=float, default=0.0625)
parser.add_argument("--eps-v", type=float, default=0.125)
parser.add_argument("--tau", type=float, default=0.5)
parser.add_argument("--q-chunk", type=int, default=1024)
parser.add_argument("--out", type=str, default="")

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# fields their lib touches even in non-patch mode
args.npatch = 1
args.patch_size = args.history
args.stride = args.history


@torch.no_grad()
def uncertainty_pass(model, data_obj, max_batches=50):
    """Per-point signals vs |error| on the test stream (levy only)."""
    model.eval()
    sigs, errs = {}, []
    for _ in range(min(data_obj["n_test_batches"], max_batches)):
        bd = utils.get_next_batch(data_obj["test_dataloader"])
        pred = model.forecasting(bd["tp_to_predict"], bd["observed_data"],
                                 bd["observed_tp"], bd["observed_mask"])
        m = bd["mask_predicted_data"].bool()
        errs.append((pred - bd["data_to_predict"]).abs()[m].cpu().numpy())
        for k, v in model.last_sig.items():
            sigs.setdefault(k, []).append(v[m].cpu().numpy())
    err = np.concatenate(errs)
    return err, {k: np.concatenate(v) for k, v in sigs.items()}


def main():
    utils.setup_seed(args.seed)
    data_obj = parse_datasets(args, patch_ts=False)
    input_dim = data_obj["input_dim"]
    print(f"dataset={args.dataset} D={input_dim} "
          f"train/val/test batches: {data_obj['n_train_batches']}/"
          f"{data_obj['n_val_batches']}/{data_obj['n_test_batches']}")

    if args.model == "ncde":
        from ncde_model import NCDEForecaster
        model = NCDEForecaster(input_dim, hidden=64, width=128).to(args.device)
    else:
        model = Forecaster(input_dim, dim=args.dim, enc_layers=args.enc_layers,
                           heads=args.heads, variant=args.model, eps=args.eps,
                           tau=args.tau, chan_axis=True, eps_v=args.eps_v,
                           q_chunk=args.q_chunk).to(args.device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"model={args.model} params={n_par/1e6:.2f}M")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val, best_state, bad, best_itr = float("inf"), None, 0, -1
    t0 = time.time()

    for itr in range(args.epoch):
        model.train()
        tl = 0.0
        for _ in range(data_obj["n_train_batches"]):
            opt.zero_grad()
            bd = utils.get_next_batch(data_obj["train_dataloader"])
            res = compute_all_losses(model, bd)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += res["loss"].item()
        model.eval()
        with torch.no_grad():
            val = evaluation(model, data_obj["val_dataloader"], data_obj["n_val_batches"])
        if not np.isfinite(val["mse"]):            # NaN guard: count as a bad epoch
            bad += 1
            print(f"epoch {itr:3d}  train {tl/data_obj['n_train_batches']:.6f}  "
                  f"val mse NaN (guarded)", flush=True)
            if bad >= args.patience:
                print(f"early stop at epoch {itr} (best {best_itr})")
                break
            continue
        marker = ""
        if val["mse"] < best_val:
            best_val, bad, best_itr = val["mse"], 0, itr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            marker = "  *"
        else:
            bad += 1
        print(f"epoch {itr:3d}  train {tl/data_obj['n_train_batches']:.6f}  "
              f"val mse {val['mse']:.6f}{marker}", flush=True)
        if bad >= args.patience:
            print(f"early stop at epoch {itr} (best {best_itr})")
            break

    if best_state is None:
        print("WARNING: no finite val epoch; evaluating final weights")
    else:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test = evaluation(model, data_obj["test_dataloader"], data_obj["n_test_batches"])
    print(f"\nTEST {args.dataset} {args.model} seed {args.seed}: "
          f"MSE {test['mse']:.6f}  MAE {test['mae']:.6f}  RMSE {test['rmse']:.6f}  "
          f"({(time.time()-t0)/60:.1f} min)")

    results = {"config": {k: v for k, v in vars(args).items() if k != "device"},
               "params_M": n_par / 1e6, "best_val_mse": best_val,
               "test": {k: v for k, v in test.items()},
               "minutes": (time.time() - t0) / 60}

    if args.model == "levy":
        err, sigs = uncertainty_pass(model, data_obj)
        ev = evaluate_signals(
            {"sigma_hat": sigs["sigma"], "trSigmaV": sigs["trSigmaV"],
             "1/Lambda": sigs["U"]}, err)
        print("\n(uncertainty, free from the same run)")
        print(format_table(ev))
        results["uncertainty"] = ev

    out = args.out or f"results_e1_{args.dataset}_{args.model}_seed{args.seed}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
