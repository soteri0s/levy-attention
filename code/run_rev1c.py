"""run_rev1c -- does the operator's edge grow with sparsity? (DECLARED_REV1c)

Thins the CONTEXT of PhysioNet / USHCN interpolation at a rate rho (after the
30% targets are drawn exactly as in REV1, so the targets and their truth are
identical to REV1 at every rho), trains the Levy model and the cosine-softmax
control on the thinned data (stationary sparse regime), and scores every
read-out on both criteria, exactly as REV1/REV1b.

Usage
  python run_rev1c.py --selftest
  python run_rev1c.py --fast
  python run_rev1c.py --dataset physionet --rho 0.5 --seed 0
  python score_rev1c.py --rev1-dir rev1_json --rev1b-dir rev1b_json
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from model import PilotModel
from train_pilot import train
from eval_uncertainty import ause
from run_uq_baselines import CFG
from data_physionet import InterpolationDataset, VARS
import rev1_lib as L
from run_rev1 import synth_records, _rid, stream_of, score_signals, decomposition_scales, CONST as CONST1
from run_rev1b import collect_soft

CONST = dict(epochs=CONST1["epochs"], bs=CONST1["bs"], lr=CONST1["lr"], target_frac=CONST1["target_frac"],
             rhos=[0.3, 0.5, 0.7], alphas=list(L.ALPHAS), split_seed_offset=12345, cfg=CFG,
             version="rev1c-2026-09-28", parent_fingerprints=["9a74b4cf692c", "cce1c3267544"])
FINGERPRINT = hashlib.sha1(json.dumps(CONST, sort_keys=True).encode()).hexdigest()[:12]

LEVY_SIGNALS = {"sigma": True, "trSigmaV": False, "sqrt_trSigmaV": True, "U": False, "sqrt_U": True,
                "Dg": False, "sqrt_Dg": True, "sigma_g": True}
SOFT_SIGNALS = {"Dg": False, "sqrt_Dg": True, "sigma_g": True, "sigma_g_kish": True,
                "vdisp": False, "sqrt_vdisp": True, "sqrtDZ": True, "partition": False}


class ThinnedDataset(InterpolationDataset):
    """REV1's InterpolationDataset with a fraction `rho` of the CONTEXT dropped.
    The target draw uses the same RNG stream as REV1 (same seed, same record
    index, same epoch), so targets are identical; the context drop is drawn from
    the same stream afterwards, so it is deterministic per (record, epoch)."""

    def __init__(self, *a, rho=0.0, **k):
        super().__init__(*a, **k)
        self.rho = float(rho)

    def __getitem__(self, i):
        t, v, x = self.recs[i]
        x = (x - self.mean[v]) / self.std[v]
        s = len(t)
        rs = np.random.RandomState((self.seed + i * 9973 + (self.epoch * 7919 if self.resample else 0)) % 2**31)
        n_tgt = max(1, min(int(self.target_frac * s), self.m_max))
        tgt = np.zeros(s, bool)
        tgt[rs.choice(s, n_tgt, replace=False)] = True
        ctx = np.where(~tgt)[0]
        n_drop = int(round(self.rho * len(ctx)))
        if n_drop > 0 and len(ctx) - n_drop >= 1:
            drop = rs.choice(ctx, n_drop, replace=False)
            keep = np.ones(s, bool); keep[tgt] = False; keep[drop] = False
        else:
            keep = ~tgt
        ot, ov, ox = t[keep], v[keep], x[keep]
        qt, qv, qx = t[tgt], v[tgt], x[tgt]

        def pad(a, size, dt):
            out = np.zeros(size, dt); out[:len(a)] = a[:size]; return out

        return {
            "obs_time": torch.from_numpy(pad(ot, self.n_max, np.float32)),
            "obs_var":  torch.from_numpy(pad(ov, self.n_max, np.int64)),
            "obs_val":  torch.from_numpy(pad(ox, self.n_max, np.float32)),
            "obs_mask": torch.from_numpy(pad(np.ones(len(ot)), self.n_max, np.float32)).bool(),
            "q_time":   torch.from_numpy(pad(qt, self.m_max, np.float32)),
            "q_var":    torch.from_numpy(pad(qv, self.m_max, np.int64)),
            "q_val":    torch.from_numpy(pad(qx, self.m_max, np.float32)),
            "q_mask":   torch.from_numpy(pad(np.ones(len(qt)), self.m_max, np.float32)).bool(),
        }


def make_data(dataset, seed, bs, rho):
    if dataset == "synth":
        splits, mean, std, n_vars = synth_records(seed=seed)
    elif dataset == "physionet":
        from data_physionet import load_all
        splits, mean, std = load_all(seed=seed); n_vars = len(VARS)
    elif dataset == "ushcn":
        from data_ushcn_interp import load_ushcn, N_VARS_USHCN
        splits, mean, std = load_ushcn(seed=seed); n_vars = N_VARS_USHCN
    else:
        raise ValueError(dataset)
    mk = lambda recs, res: ThinnedDataset(recs, mean, std, target_frac=CONST["target_frac"], seed=seed,
                                          resample_each_epoch=res, rho=rho)
    tr, va, te = mk(splits["train"], True), mk(splits["val"], False), mk(splits["test"], False)
    return tr, va, te, DataLoader(va, batch_size=bs), DataLoader(te, batch_size=bs), n_vars


@torch.no_grad()
def collect_levy(model, dl, device):
    """Levy read-outs only (no MC dropout / K-draw: not part of this protocol)."""
    model.eval(); model.dec.mode = "mean"
    acc = {k: [] for k in ["mu", "y", "rid", "Lambda", "U", "trSigmaV", "sigma", "Dg", "sigma_g", "n_ctx"]}
    off = 0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["q_mask"]
        mu, _, sig = model(batch)
        acc["mu"].append(mu[m].cpu().numpy()); acc["y"].append(batch["q_val"][m].cpu().numpy())
        acc["rid"].append(_rid(batch, off).cpu().numpy()); off += m.shape[0]
        for k in ("Lambda", "U", "trSigmaV", "sigma"):
            acc[k].append(sig[k][m].cpu().numpy())
        with torch.enable_grad():
            pr = L.levy_projected(model, batch)
        assert torch.allclose(pr["mu"], mu, atol=1e-4, rtol=1e-3), "projected path disagrees with forward"
        for k in ("Dg", "sigma_g"):
            acc[k].append(pr[k][m].cpu().numpy())
        nctx = batch["obs_mask"].sum(1, keepdim=True).expand_as(m)
        acc["n_ctx"].append(nctx[m].cpu().numpy())
    d = {k: np.concatenate(v) for k, v in acc.items()}
    d["sqrt_trSigmaV"] = np.sqrt(np.maximum(d["trSigmaV"], 0)); d["sqrt_U"] = np.sqrt(np.maximum(d["U"], 0))
    d["sqrt_Dg"] = np.sqrt(np.maximum(d["Dg"], 0))
    return d


def rank(u, err):
    return {"spearman": L.spearman(u, err), "ause": float(ause(u, err))}


def run(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    C = dict(CONST)
    if args.fast:
        C.update(epochs=1, bs=16)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr, va, te, va_dl, te_dl, n_vars = make_data(args.dataset, args.seed, C["bs"], args.rho)
    t0 = time.time()
    R = {"dataset": args.dataset, "seed": args.seed, "rho": args.rho, "fingerprint": FINGERPRINT,
         "constants": C, "fast": bool(args.fast), "n_val_records": len(va), "n_test_records": len(te)}
    ref_path = os.path.join(args.ref_dir, f"levy_ref_{args.dataset}_seed{args.seed}.npz")
    ref = dict(np.load(ref_path)) if os.path.exists(ref_path) else None
    R["levy_ref_found"] = ref is not None
    arrays = {}

    # ---- Levy ------------------------------------------------------------------
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    base = PilotModel(n_vars, **CFG).to(device)
    R["levy_val_mse"] = train(base, tr, va, C["epochs"], C["bs"], C["lr"], device, f"levy{args.seed}r{args.rho}")
    lv, lt = collect_levy(base, va_dl, device), collect_levy(base, te_dl, device)
    del base
    if ref is not None:
        assert np.allclose(ref["y"], lt["y"]), "target set differs from REV1 (thinning must not touch targets)"
    A, B = L.record_split(lv["rid"], args.seed)
    stream = stream_of(lv, lt)
    R["levy_test_mae"] = float(np.abs(lt["y"] - lt["mu"]).mean())
    R["levy_val_mae"] = float(np.abs(lv["y"] - lv["mu"]).mean())
    R["context_size_test"] = {"mean": float(lt["n_ctx"].mean()), "median": float(np.median(lt["n_ctx"]))}
    R["lambda_quantiles_test"] = {str(q): float(np.quantile(lt["Lambda"], q)) for q in (0, .05, .25, .5, .75, .95, 1)}
    S_levy = score_signals(stream, lv, lt, LEVY_SIGNALS, A, B)
    S_levy.update(decomposition_scales(stream, lv, lt, A, B))
    print(f"[{args.dataset} rho{args.rho} s{args.seed}] levy done @ {(time.time()-t0)/60:.1f} min  MAE {R['levy_test_mae']:.4f}  "
          f"Dg AUSE {S_levy['Dg']['ause']:.3f}  sigma_g AUSE {S_levy['sigma_g']['ause']:.3f}  "
          f"median Lambda {R['lambda_quantiles_test']['0.5']:.1f}  ctx {R['context_size_test']['mean']:.1f}", flush=True)
    for pref, d in (("levy_val", lv), ("levy_test", lt)):
        for k, v in d.items():
            arrays[f"{pref}/{k}"] = v

    # ---- cosine-softmax control --------------------------------------------------
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    soft = L.install_control(PilotModel(n_vars, **{**CFG, "variant": "softmax"}), "softmax").to(device)
    R["softmax_val_mse"] = train(soft, tr, va, C["epochs"], C["bs"], C["lr"], device, f"soft{args.seed}r{args.rho}")
    sv, st = collect_soft(soft, va_dl, device, False), collect_soft(soft, te_dl, device, False)
    del soft
    assert np.allclose(st["y"], lt["y"]), "query sets differ between models"
    stream_s = stream_of(sv, st)
    R["softmax_test_mae"] = float(np.abs(st["y"] - st["mu"]).mean())
    R["softmax_val_mae"] = float(np.abs(sv["y"] - sv["mu"]).mean())
    S_soft = score_signals(stream_s, sv, st, SOFT_SIGNALS, A, B)
    e_l, e_s = np.abs(lt["y"] - lt["mu"]), np.abs(st["y"] - st["mu"])
    cross = {"levy_signals_vs_softmax_err": {k: rank(lt[k], e_s) for k in ("sigma", "trSigmaV", "U", "Dg", "sigma_g")},
             "softmax_signals_vs_levy_err": {k: rank(st[k], e_l) for k in ("Dg", "sigma_g", "vdisp", "sqrtDZ")},
             "levy_signals_vs_own_err": {k: rank(lt[k], e_l) for k in ("sigma", "trSigmaV", "U", "Dg", "sigma_g")},
             "softmax_signals_vs_own_err": {k: rank(st[k], e_s) for k in ("Dg", "sigma_g", "vdisp", "sqrtDZ")},
             "err_corr_levy_softmax": L.pearson(e_l, e_s)}
    print(f"[{args.dataset} rho{args.rho} s{args.seed}] softmax done @ {(time.time()-t0)/60:.1f} min  MAE {R['softmax_test_mae']:.4f}  "
          f"Dg AUSE {S_soft['Dg']['ause']:.3f}  sqrtDZ AUSE {S_soft['sqrtDZ']['ause']:.3f}", flush=True)
    for pref, d in (("softmax_val", sv), ("softmax_test", st)):
        for k, v in d.items():
            arrays[f"{pref}/{k}"] = v

    R["scores"] = {"levy": S_levy, "softmax": S_soft}
    R["cross_model"] = cross
    R["dilution"] = {"levy[Dg,U]": L.dilution(lt["Dg"], lt["U"], e_l), "levy[trSigmaV,U]": L.dilution(lt["trSigmaV"], lt["U"], e_l)}
    R["reliability"] = {"levy[Dg]": L.reliability(lt["Dg"], lt["U"], e_l)}
    R["minutes"] = round((time.time() - t0) / 60, 2)
    tag = f"rev1c_{args.dataset}_rho{args.rho}_seed{args.seed}" + ("_fast" if args.fast else "")
    json.dump(R, open(os.path.join(args.out_dir, tag + ".json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.out_dir, tag + "_arrays.npz"), **arrays)
    print(f"REV1C_{args.dataset.upper()}_RHO{args.rho}_SEED{args.seed}_DONE ({R['minutes']} min) fingerprint {FINGERPRINT}", flush=True)


def selftest():
    torch.manual_seed(0); np.random.seed(0)
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}"); ok = ok and bool(cond)
    splits, mean, std, n_vars = synth_records(seed=0)
    recs = splits["val"]
    base = InterpolationDataset(recs, mean, std, target_frac=0.3, seed=0, resample_each_epoch=False)
    # T1: targets identical to REV1's loader at every rho; context reduced by rho
    for rho in (0.0, 0.3, 0.5, 0.7):
        th = ThinnedDataset(recs, mean, std, target_frac=0.3, seed=0, resample_each_epoch=False, rho=rho)
        same, ratios = True, []
        for i in range(len(recs)):
            a, b = base[i], th[i]
            same &= bool(torch.equal(a["q_time"], b["q_time"]) and torch.equal(a["q_val"], b["q_val"]) and torch.equal(a["q_mask"], b["q_mask"]))
            ratios.append(float(b["obs_mask"].sum()) / float(a["obs_mask"].sum()))
        check(f"T1a rho={rho}: targets identical to REV1 loader", same)
        check(f"T1b rho={rho}: context kept fraction == 1-rho (+-0.02)", abs(np.mean(ratios) - (1 - rho)) < 0.02, f"kept={np.mean(ratios):.3f}")
    # T1c: thinned context is a subset of the unthinned context, and training resampling changes both draws
    th = ThinnedDataset(recs, mean, std, target_frac=0.3, seed=0, resample_each_epoch=True, rho=0.5)
    a0 = th[0]; th.set_epoch(1); a1 = th[0]
    check("T1c resampling changes targets and context across epochs", not torch.equal(a0["q_time"], a1["q_time"]) and not torch.equal(a0["obs_time"], a1["obs_time"]))
    ta = set(base[3]["obs_time"][base[3]["obs_mask"]].tolist()); tb = set(ThinnedDataset(recs, mean, std, target_frac=0.3, seed=0, resample_each_epoch=False, rho=0.5)[3]["obs_time"][:].tolist()) - {0.0}
    check("T1d thinned context subset of full context", tb <= ta)
    # T2: projected paths agree with the forward pass for both models on a thinned batch
    dl = DataLoader(ThinnedDataset(recs, mean, std, target_frac=0.3, seed=0, resample_each_epoch=False, rho=0.5), batch_size=4)
    batch = next(iter(dl))
    mdl = PilotModel(n_vars, **CFG).eval(); mdl.dec.mode = "mean"
    with torch.no_grad():
        mu, _, _ = mdl(batch)
    pr = L.levy_projected(mdl, batch)
    check("T2a levy projected mu == forward mu", torch.allclose(pr["mu"], mu, atol=1e-5))
    d = collect_levy(mdl, dl, "cpu")
    check("T2b levy collection finite, Dg >= 0", bool(np.isfinite(d["Dg"]).all() and (d["Dg"] >= 0).all() and np.isfinite(d["sigma_g"]).all()))
    from run_rev1b import softmax_projected
    soft = L.install_control(PilotModel(n_vars, **{**CFG, "variant": "softmax"}), "softmax").eval()
    with torch.no_grad():
        mu_s, _, _ = soft(batch)
    prs = softmax_projected(soft, batch, False)
    check("T2c softmax projected mu == forward mu", torch.allclose(prs["mu"], mu_s, atol=1e-5))
    print("SELFTEST", "PASSED" if ok else "FAILED", "| fingerprint", FINGERPRINT)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["physionet", "ushcn", "synth"], default="physionet")
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--ref-dir", default="levy_ref")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.fast:
        args.dataset = "synth"
    assert args.rho in CONST["rhos"] or args.fast, f"rho must be one of {CONST['rhos']}"
    run(args)


if __name__ == "__main__":
    main()
