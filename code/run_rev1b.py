"""run_rev1b -- the projected disagreement on the softmax controls (DECLARED_REV1b).

Question left open by REV1: is it the head projection, or the operator, that
carries the R5 result? REV1 measured D_g = sum_h g_h^T Sigma_V^h g_h only on
the Levy layer. Here the same read-out is taken from the paper's cosine-softmax
control and from a dot-product control, retrained with the REV1 recipe and
seeds (checkpoints were not saved), with

    Sigma_V^{soft,h} = sum_i alpha_i v_i v_i^T - a_h a_h^T      (alpha = softmax weights)
    D_g,h            = sum_i alpha_i (g_h . v_i)^2 - (g_h . a_h)^2
    sigma_g^soft     = sqrt( sum_h D_g,h / Z_h )                (transplanted rule, projected)
    sigma_g^kish     = sqrt( sum_h D_g,h * sum_i alpha_{h,i}^2 )

and g = d mu / d a from one backward pass through the head, exactly as for the
Levy layer. Scored on the control's own errors (both criteria, A/B conformal)
and cross-model against the REV1 Levy model's errors on the same test queries
(the Levy arrays are shipped with the package, levy_ref_<ds>_seed<k>.npz).

Usage
  python run_rev1b.py --selftest
  python run_rev1b.py --fast
  python run_rev1b.py --dataset physionet --seed 0
  python score_rev1b.py
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

from model import PilotModel
from train_pilot import train
from eval_uncertainty import ause
from run_uq_baselines import CFG
import rev1_lib as L
from run_rev1 import make_data, _rid, stream_of, score_signals, CONST as CONST1

CONST = dict(epochs=CONST1["epochs"], bs=CONST1["bs"], lr=CONST1["lr"], target_frac=CONST1["target_frac"],
             alphas=list(L.ALPHAS), split_seed_offset=12345, cfg=CFG, version="rev1b-2026-09-27",
             parent_fingerprint="9a74b4cf692c")
FINGERPRINT = hashlib.sha1(json.dumps(CONST, sort_keys=True).encode()).hexdigest()[:12]

SIGNALS = {"Dg": False, "sqrt_Dg": True, "sigma_g": True, "sigma_g_kish": True,
           "vdisp": False, "sqrt_vdisp": True, "sqrtDZ": True, "partition": False}


def softmax_projected(model, batch, dot: bool):
    """Per-head projected disagreement of a softmax layer (cosine or dot logits)."""
    dec = model.dec
    B, m = batch["q_time"].shape
    with torch.no_grad():
        enc = model.encode(batch)
        qf = model.tfour(batch["q_time"]) + model.var_emb(batch["q_var"])
        q = dec._fold(dec.q_proj(qf)); k = dec._fold(dec.k_proj(enc)); v = dec._fold(dec.v_proj(enc))
        if dot:
            logits = torch.bmm(q, k.transpose(1, 2)) / (dec.dh ** 0.5)
        else:
            logits = dec.xi * torch.bmm(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(1, 2))
        bad = ~batch["obs_mask"].repeat_interleave(dec.h, 0).unsqueeze(1)
        logits = logits.masked_fill(bad, float("-inf"))
        w = torch.nan_to_num(F.softmax(logits, dim=-1))                       # (BH,m,n)
        Z = torch.exp(logits.masked_fill(logits == float("-inf"), -1e30)).sum(-1)
        kish_inv = (w * w).sum(-1)
        a = torch.bmm(w, v)                                                    # (BH,m,dh)
    a_cat = a.reshape(B, dec.h, m, dec.dh).permute(0, 2, 1, 3).reshape(B, m, -1).detach().requires_grad_(True)
    with torch.enable_grad():
        mu = model.out_head(model.pre_head(dec.out_proj(a_cat)))[..., 0]
        (g_cat,) = torch.autograd.grad(mu.sum(), a_cat)
    with torch.no_grad():
        g = g_cat.reshape(B, m, dec.h, dec.dh).permute(0, 2, 1, 3).reshape(B * dec.h, m, dec.dh)
        u = torch.bmm(g, v.transpose(1, 2))                                    # (BH,m,n): g_h . v_i
        gm = (g * a).sum(-1)
        Dg_h = ((w * u * u).sum(-1) - gm * gm).clamp_min(0.0)
        agg_sum = lambda x: x.reshape(B, dec.h, m).sum(1)
        out = {"mu": mu.detach(), "Dg": agg_sum(Dg_h),
               "sigma_g": torch.sqrt(agg_sum(Dg_h / (Z + 1e-12)) + 1e-12),
               "sigma_g_kish": torch.sqrt(agg_sum(Dg_h * kish_inv) + 1e-12)}
    return out


@torch.no_grad()
def collect_soft(model, dl, device, dot):
    model.eval()
    acc = {k: [] for k in ["mu", "y", "rid", "partition", "entropy", "vdisp", "kish", "sqrtDZ", "sqrtDkish",
                           "Dg", "sigma_g", "sigma_g_kish"]}
    off = 0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        msk = batch["q_mask"]
        mu, _, sig = model(batch)
        acc["mu"].append(mu[msk].cpu().numpy()); acc["y"].append(batch["q_val"][msk].cpu().numpy())
        acc["rid"].append(_rid(batch, off).cpu().numpy()); off += msk.shape[0]
        for k in ("partition", "entropy", "vdisp", "kish", "sqrtDZ", "sqrtDkish"):
            acc[k].append(sig[k][msk].cpu().numpy())
        with torch.enable_grad():
            pr = softmax_projected(model, batch, dot)
        assert torch.allclose(pr["mu"], mu, atol=1e-4, rtol=1e-3), "projected path disagrees with forward"
        for k in ("Dg", "sigma_g", "sigma_g_kish"):
            acc[k].append(pr[k][msk].cpu().numpy())
    d = {k: np.concatenate(v) for k, v in acc.items()}
    d["sqrt_Dg"] = np.sqrt(np.maximum(d["Dg"], 0)); d["sqrt_vdisp"] = np.sqrt(np.maximum(d["vdisp"], 0))
    return d


def rank(u, err):
    return {"spearman": L.spearman(u, err), "ause": float(ause(u, err))}


def run(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    C = dict(CONST)
    if args.fast:
        C.update(epochs=1, bs=16)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr, va, te, va_dl, te_dl, n_vars = make_data(args.dataset, args.seed, C["bs"])
    t0 = time.time()
    R = {"dataset": args.dataset, "seed": args.seed, "fingerprint": FINGERPRINT, "constants": C, "fast": bool(args.fast)}
    ref_path = os.path.join(args.ref_dir, f"levy_ref_{args.dataset}_seed{args.seed}.npz")
    ref = dict(np.load(ref_path)) if os.path.exists(ref_path) else None
    R["levy_ref_found"] = ref is not None
    out = {}
    for kind, dot in (("softmax", False), ("dotsoftmax", True)):
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        mdl = L.install_control(PilotModel(n_vars, **{**CFG, "variant": "softmax"}), kind).to(device)
        R[f"{kind}_val_mse"] = train(mdl, tr, va, C["epochs"], C["bs"], C["lr"], device, f"{kind[:4]}{args.seed}")
        sv, st = collect_soft(mdl, va_dl, device, dot), collect_soft(mdl, te_dl, device, dot)
        del mdl
        A, B = L.record_split(sv["rid"], args.seed)
        stream = stream_of(sv, st)
        S = score_signals(stream, sv, st, SIGNALS, A, B)
        # the one-parameter scale s = a*sqrt(Dg) as the REV1 decomposition fit collapsed to
        R[f"{kind}_test_mae"] = float(np.abs(st["y"] - st["mu"]).mean())
        e_own = np.abs(st["y"] - st["mu"])
        cross = {}
        if ref is not None:
            assert np.allclose(ref["y"], st["y"]), "query sets differ from the REV1 Levy run"
            e_levy = np.abs(ref["y"] - ref["mu"])
            cross["soft_projected_vs_levy_err"] = {k: rank(st[k], e_levy) for k in ("Dg", "sigma_g", "sigma_g_kish", "vdisp", "sqrtDZ")}
            cross["levy_signals_vs_this_soft_err"] = {k: rank(ref[k], e_own) for k in ("Dg", "sigma_g", "trSigmaV", "sigma")}
            cross["levy_signals_vs_levy_err"] = {k: rank(ref[k], e_levy) for k in ("Dg", "sigma_g", "trSigmaV", "sigma")}
            cross["err_corr"] = L.pearson(e_levy, e_own)
        out[kind] = {"scores": S, "cross": cross, "dilution": L.dilution(st["Dg"], st["partition"], e_own)}
        for pref, d in ((f"{kind}_val", sv), (f"{kind}_test", st)):
            for k, v in d.items():
                R.setdefault("_arrays", {})[f"{pref}/{k}"] = v
        print(f"[{args.dataset} s{args.seed}] {kind} done @ {(time.time()-t0)/60:.1f} min  MAE {R[f'{kind}_test_mae']:.4f}  "
              f"Dg AUSE {S['Dg']['ause']:.3f}  sqrtDZ AUSE {S['sqrtDZ']['ause']:.3f}", flush=True)
    arrays = R.pop("_arrays")
    R["results"] = out
    R["minutes"] = round((time.time() - t0) / 60, 2)
    tag = f"rev1b_{args.dataset}_seed{args.seed}" + ("_fast" if args.fast else "")
    json.dump(R, open(os.path.join(args.out_dir, tag + ".json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.out_dir, tag + "_arrays.npz"), **arrays)
    print(f"REV1B_{args.dataset.upper()}_SEED{args.seed}_DONE ({R['minutes']} min) fingerprint {FINGERPRINT}", flush=True)


def selftest():
    torch.manual_seed(0); np.random.seed(0)
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}"); ok = ok and bool(cond)
    n_vars, B, n, m = 6, 3, 40, 7
    batch = {"obs_time": torch.rand(B, n), "obs_var": torch.randint(0, n_vars, (B, n)),
             "obs_val": torch.randn(B, n), "obs_mask": torch.rand(B, n) < 0.9,
             "q_time": torch.rand(B, m), "q_var": torch.randint(0, n_vars, (B, m)),
             "q_val": torch.randn(B, m), "q_mask": torch.rand(B, m) < 0.8}
    for kind, dot in (("softmax", False), ("dotsoftmax", True)):
        mdl = L.install_control(PilotModel(n_vars, **{**CFG, "variant": "softmax"}), kind).eval()
        with torch.no_grad():
            mu, _, sig = mdl(batch)
        pr = softmax_projected(mdl, batch, dot)
        check(f"T1 {kind}: projected mu == forward mu", torch.allclose(pr["mu"], mu, atol=1e-5))
        # T2: explicit check with random w on one head/query: D = sum_i a_i (w.v_i)^2 - (w.a)^2 == w^T Sigma w
        dec = mdl.dec
        with torch.no_grad():
            enc = mdl.encode(batch); qf = mdl.tfour(batch["q_time"]) + mdl.var_emb(batch["q_var"])
            q = dec._fold(dec.q_proj(qf)); k = dec._fold(dec.k_proj(enc)); v = dec._fold(dec.v_proj(enc))
            logits = (torch.bmm(q, k.transpose(1, 2)) / dec.dh ** 0.5) if dot else dec.xi * torch.bmm(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(1, 2))
            bad = ~batch["obs_mask"].repeat_interleave(dec.h, 0).unsqueeze(1)
            w = torch.nan_to_num(F.softmax(logits.masked_fill(bad, float("-inf")), dim=-1))
            a = torch.bmm(w, v)
            wv = torch.randn(dec.dh)
            Sig = torch.einsum("bmi,bid,bie->bmde", w, v, v) - torch.einsum("bmd,bme->bmde", a, a)
            explicit = torch.einsum("d,bmde,e->bm", wv, Sig, wv)
            u = torch.einsum("d,bid->bi", wv, v).unsqueeze(1)
            cheap = (w * u * u).sum(-1) - (torch.einsum("d,bmd->bm", wv, a)) ** 2
        check(f"T2 {kind}: cheap projection == explicit w^T Sigma_V^soft w", torch.allclose(cheap, explicit, atol=1e-4, rtol=1e-4))
        check(f"T3 {kind}: D_g >= 0 and finite", bool(torch.isfinite(pr["Dg"]).all() and (pr["Dg"] >= 0).all()))
    print("SELFTEST", "PASSED" if ok else "FAILED", "| fingerprint", FINGERPRINT)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["physionet", "ushcn", "synth"], default="physionet")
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
    run(args)


if __name__ == "__main__":
    main()
