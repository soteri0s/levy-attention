"""E2 pilot: does sigma_hat(q) predict per-query error, and does it beat
(a) the paper's old 1/Lambda signal and (b) MC-dropout?

Runs, in order:
  1. train PilotModel(variant='levy')     -- deterministic-mean path, exact grads
  2. train PilotModel(variant='softmax')  -- matched control (partition-fn / entropy)
  3. eval on test:
       levy model  : sigma_hat | 1/Lambda | trSigmaV | K-draw spread | MC-dropout(20)
       softmax ctrl: partition-fn | entropy | MC-dropout(20)
  4. print decision table + verdict per the pre-registered rules.

Cost: ~2-4 GPU-hours end-to-end on one RTX 4090 / A100.
Usage:
    python train_pilot.py                 # full pilot
    python train_pilot.py --fast          # 10-min smoke test (subset, few epochs)
"""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_physionet import load_all, InterpolationDataset, VARS
from model import PilotModel
from eval_uncertainty import evaluate_signals, format_table


def train(model, tr_ds, va_ds, epochs, bs, lr, device, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = float("inf"), None
    va_dl = DataLoader(va_ds, batch_size=bs)
    for ep in range(epochs):
        tr_ds.set_epoch(ep)
        dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=2)
        model.train()
        tl, nb = 0.0, 0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model.loss(batch)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item(); nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = sum(model.loss({k: v.to(device) for k, v in b.items()}).item()
                     for b in va_dl) / max(len(va_dl), 1)
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"[{tag}] epoch {ep+1:3d}/{epochs}  train {tl/nb:.4f}  val {vl:.4f}"
              f"{'  *' if vl == best else ''}", flush=True)
    model.load_state_dict(best_state)
    return best


@torch.no_grad()
def collect(model, dl, device, mc_passes=20, k_draw=8):
    """-> per-query arrays: err + every uncertainty signal for this model."""
    model.eval()
    errs, sig_acc = [], {}
    mc_acc, kd_acc = [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, _, sig = model(batch)
        m = batch["q_mask"]
        errs.append((mu - batch["q_val"]).abs()[m].cpu().numpy())
        for k, v in sig.items():
            sig_acc.setdefault(k, []).append(v[m].cpu().numpy())
        # K-draw spread (levy only)
        if hasattr(model.dec, "k_draw_spread"):
            enc = model.encode(batch)
            qf = model.tfour(batch["q_time"]) + model.var_emb(batch["q_var"])
            _, spread = model.dec.k_draw_spread(qf, batch["q_time"], enc,
                                               batch["obs_time"],
                                               key_mask=batch["obs_mask"], K=k_draw)
            kd_acc.append(spread[m].cpu().numpy())
        # MC-dropout: train-mode dropout, deterministic decode
        preds = []
        model.train()
        if hasattr(model.dec, "mode"):
            model.dec.mode = "mean"
        for _ in range(mc_passes):
            mu_i, _, _ = model(batch)
            preds.append(mu_i[m].cpu().numpy())
        model.eval()
        mc_acc.append(np.std(np.stack(preds), 0))
    out = {k: np.concatenate(v) for k, v in sig_acc.items()}
    out["mc_dropout"] = np.concatenate(mc_acc)
    if kd_acc:
        out["k_draw_spread"] = np.concatenate(kd_acc)
    return np.concatenate(errs), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--enc-layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--eps", type=float, default=0.125)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_pilot.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    splits, mean, std = load_all(seed=args.seed)
    if args.fast:
        for k in splits: splits[k] = splits[k][:200]
        args.epochs = 5
    print({k: len(v) for k, v in splits.items()})
    mk = lambda recs, res: InterpolationDataset(recs, mean, std, seed=args.seed,
                                                resample_each_epoch=res)
    tr, va, te = mk(splits["train"], True), mk(splits["val"], False), mk(splits["test"], False)
    te_dl = DataLoader(te, batch_size=args.bs)

    t0 = time.time()
    results = {"config": vars(args)}

    # ---- 1. Levy variant -------------------------------------------------
    levy = PilotModel(len(VARS), args.dim, args.enc_layers, args.heads,
                      variant="levy", eps=args.eps, tau=args.tau).to(device)
    results["levy_val_mse"] = train(levy, tr, va, args.epochs, args.bs, args.lr, device, "levy")

    # ---- 2. Softmax control ---------------------------------------------
    ctrl = PilotModel(len(VARS), args.dim, args.enc_layers, args.heads,
                      variant="softmax").to(device)
    results["softmax_val_mse"] = train(ctrl, tr, va, args.epochs, args.bs, args.lr, device, "softmax")

    # ---- 3. Signal collection -------------------------------------------
    err_l, sig_l = collect(levy, te_dl, device)
    err_s, sig_s = collect(ctrl, te_dl, device)
    results["levy_test_mae"] = float(err_l.mean())
    results["softmax_test_mae"] = float(err_s.mean())

    ev_l = evaluate_signals(
        {"sigma_hat (ours)": sig_l["sigma"], "1/Lambda (paper)": sig_l["U"],
         "trSigmaV only": sig_l["trSigmaV"], "k_draw_spread": sig_l["k_draw_spread"],
         "mc_dropout (20x)": sig_l["mc_dropout"]}, err_l)
    ev_s = evaluate_signals(
        {"softmax partition-fn": sig_s["partition"], "softmax entropy": sig_s["entropy"],
         "mc_dropout (20x)": sig_s["mc_dropout"]}, err_s)
    results["levy_signals"], results["softmax_signals"] = ev_l, ev_s

    print("\n=== LEVY MODEL (same-backbone signals vs |error|) ===")
    print(format_table(ev_l))
    print("\n=== SOFTMAX CONTROL ===")
    print(format_table(ev_s))

    # ---- 4. Pre-registered verdict --------------------------------------
    s, u, mc = (ev_l["sigma_hat (ours)"], ev_l["1/Lambda (paper)"], ev_l["mc_dropout (20x)"])
    beats_u = s["ause"] < u["ause"] and s["spearman"] > u["spearman"]
    beats_mc = s["ause"] <= mc["ause"] * 1.02          # within 2% counts as parity+cost win
    acc_ok = results["levy_test_mae"] <= 1.05 * results["softmax_test_mae"]
    if beats_u and beats_mc and acc_ok:
        verdict = "GREEN: sigma_hat beats 1/Lambda and matches/beats MC-dropout at 1/20 cost, at accuracy parity. Proceed to full E1-E7."
    elif beats_u and acc_ok:
        verdict = "YELLOW: sigma_hat beats 1/Lambda but trails MC-dropout. Story becomes 'near-dropout quality at 1/20 cost'. Check L/eps before deciding."
    elif not acc_ok:
        verdict = "YELLOW-ACC: uncertainty ok but Levy layer costs >5% accuracy vs softmax. Raise L (smaller eps) and rerun."
    else:
        verdict = "RED: sigma_hat does not beat 1/Lambda. Central claim fails -- learned for ~$5 instead of $13,680."
    results["verdict"] = verdict
    results["wall_clock_min"] = (time.time() - t0) / 60
    print(f"\nVERDICT: {verdict}")
    print(f"levy MAE {results['levy_test_mae']:.4f} | softmax MAE {results['softmax_test_mae']:.4f}"
          f" | {results['wall_clock_min']:.1f} min")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
