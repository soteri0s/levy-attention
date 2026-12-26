"""E1 baselines: MC dropout + softmax value-dispersion on the FORECASTING
protocol, all three datasets. Extends tab:unc_fore with paid/control rows.

Per (dataset, seed):
  levy model   : train under the benchmark loop; on the test stream collect
                 free signals AND the 20-pass MC-dropout spread on the SAME
                 batches / error stream (deterministic eval errors).
  softmax model: train the matched control; collect vdisp / partition /
                 entropy on its own error stream.

Run from t-PatchGNN/e1/. Usage:
  python e1_bl.py --dataset activity --history 3000 --batch_size 32 \
      --model levy --seed 1
Output: results_e1bl_{dataset}_{model}_seed{seed}.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.append("..")
import lib.utils as utils
from lib.parse_datasets import parse_datasets
from lib.evaluation import compute_all_losses, evaluation

from levy_forecaster import Forecaster
from eval_uncertainty import evaluate_signals

parser = argparse.ArgumentParser("E1 forecasting baselines")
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
parser.add_argument("--model", type=str, default="levy", choices=["levy", "softmax"])
parser.add_argument("--mc", type=int, default=20)
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args.npatch = 1
args.patch_size = args.history
args.stride = args.history


@torch.no_grad()
def combined_pass(model, data_obj, mc_passes, max_batches=50):
    """Deterministic errors + signals + (levy) MC-dropout spread, same batches."""
    sigs, errs, mc = {}, [], []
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
        if mc_passes > 0:
            model.train()                      # dropout ON; decode stays mean path
            preds = torch.stack([
                model.forecasting(bd["tp_to_predict"], bd["observed_data"],
                                  bd["observed_tp"], bd["observed_mask"])
                for _ in range(mc_passes)])
            model.eval()
            mc.append(preds.std(0)[m].cpu().numpy())
    err = np.concatenate(errs)
    out = {k: np.concatenate(v) for k, v in sigs.items()}
    if mc:
        out["mc_dropout"] = np.concatenate(mc)
    return err, out


def main():
    utils.setup_seed(args.seed)
    data_obj = parse_datasets(args, patch_ts=False)
    input_dim = data_obj["input_dim"]
    model = Forecaster(input_dim, variant=args.model).to(args.device)
    print(f"{args.dataset} {args.model} seed {args.seed} D={input_dim}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val, best_state, bad = float("inf"), None, 0
    t0 = time.time()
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
            best_val, bad = val["mse"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test = evaluation(model, data_obj["test_dataloader"], data_obj["n_test_batches"])
    mins = (time.time() - t0) / 60
    print(f"TEST mse {test['mse']:.6f} ({mins:.1f} min)", flush=True)

    mc = args.mc if args.model == "levy" else 0
    err, sigs = combined_pass(model, data_obj, mc)
    if args.model == "levy":
        keys = {"sigma_hat": sigs["sigma"], "trSigmaV": sigs["trSigmaV"],
                "1/Lambda": sigs["U"], "mc_dropout": sigs["mc_dropout"]}
    else:
        keys = {"vdisp": sigs["vdisp"], "partition": sigs["partition"],
                "entropy": sigs["entropy"]}
    ev = evaluate_signals(keys, err)
    R = {"dataset": args.dataset, "model": args.model, "seed": args.seed,
         "test_mse": float(test["mse"]), "minutes": mins,
         "signals": {k: {"spearman": v["spearman"], "ause": v["ause"]}
                     for k, v in ev.items() if not k.startswith("_")}}
    print(json.dumps(R["signals"], indent=1), flush=True)
    out = f"results_e1bl_{args.dataset}_{args.model}_seed{args.seed}.json"
    with open(out, "w") as f:
        json.dump(R, f, indent=2)
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
