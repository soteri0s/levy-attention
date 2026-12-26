"""run_rev3_depth -- the operator in several layers (protocol: DECLARED_REV3_DEPTH.md).

One call = one (dataset, seed, arm). Arms (model_depth.ARMS):
  A1  Levy in all three encoder blocks + Levy decode
  A2  Levy in the last encoder block only + Levy decode
  C1  cosine-softmax in all three encoder blocks + cosine decode (control of A1)
  K5  the paper's model (A0) with grid 32x16, PhysioNet only (optional arm)
A0 (the paper's model) and C0 (its cosine control) are the REV1 / REV1b runs and
are not rerun; score_rev3_depth.py reads them from their result folders.

Per arm it measures, with the REV1 recipe, splits and masks:
  * decode-layer read-outs scored on own errors under both criteria (REV1
    scorecard: Spearman, AUSE, calibrated CRPS, Gaussian coverage, pooled
    conformal) PLUS the record-level (HCP) conformal wrapper of rev5
  * the decomposition scale s^2 = a Dg + b/Lambda + c (Levy arms)
  * encoder-layer signals carried to the query (K3): rankers, and as extra
    terms b_l / Lambda_bar^(l) in the scale fit
  * thinning ratios per Levy layer, re-encoded and frozen keys (K4)
  * test MAE, parameter count, forward wall-clock (K1)

Usage
  python run_rev3_depth.py --selftest                       # no data, no GPU
  python run_rev3_depth.py --fast --arm A1                  # synthetic smoke run (CPU ok)
  python run_rev3_depth.py --dataset physionet --seed 0 --arm A1
  python run_rev3_depth.py --dataset ushcn --seed 0 --arm all   # A1, A2, C1
  python score_rev3_depth.py --rev1-dir ... --rev1b-dir ...
Outputs: rev3_<dataset>_<arm>_seed<k>.json and _arrays.npz.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch

from model import PilotModel
from train_pilot import train
from eval_uncertainty import ause
from run_uq_baselines import CFG
import rev1_lib as L
import rev3_lib as R3
from run_rev1 import make_data, _rid, stream_of, score_signals, decomposition_scales, CONST as CONST1
from run_rev1b import softmax_projected
from model_depth import ARMS, K5_GRID, DepthModel, TimeAttnBlock, build_arm, n_params

CONST = dict(epochs=CONST1["epochs"], bs=CONST1["bs"], lr=CONST1["lr"], target_frac=CONST1["target_frac"],
             alphas=list(L.ALPHAS), thinning_pis=[0.9, 0.7, 0.5, 0.3], thinning_draws=3,
             split_seed_offset=12345, cfg=CFG, arms=ARMS, k5_grid=K5_GRID,
             version="rev3-depth-2026-11-03", parent_fingerprint="9a74b4cf692c")
FINGERPRINT = hashlib.sha1(json.dumps(CONST, sort_keys=True).encode()).hexdigest()[:12]

LEVY_SIGNALS = {"sigma": True, "trSigmaV": False, "sqrt_trSigmaV": True, "U": False, "sqrt_U": True,
                "Dg": False, "sqrt_Dg": True, "sigma_g": True}
SOFT_SIGNALS = {"vdisp": False, "sqrt_vdisp": True, "sqrtDZ": True, "partition": False,
                "Dg": False, "sqrt_Dg": True, "sigma_g": True}
ENC_KEYS = ("Lambda", "Lambda_noself", "trSigmaV", "sigma")       # per-token encoder signals carried to the query


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect(model, dl, device):
    """Decode-layer read-outs (own stream) and encoder-layer signals carried to the query."""
    model.eval()
    levy = model.dec_kind == "levy"
    if levy:
        model.dec.mode = "mean"
    keys = ["mu", "y", "rid"] + (["Lambda", "U", "trSigmaV", "sigma", "Dg", "sigma_g"] if levy
                                 else ["partition", "vdisp", "sqrtDZ", "Dg", "sigma_g"])
    tb = model.time_blocks()
    enc_keys = []
    for i, b in tb:
        for k in ENC_KEYS:
            if k in ("trSigmaV", "sigma") and b.kind == "cos":
                continue
            enc_keys.append(f"enc{i}_{k}")
        if b.kind == "cos":
            enc_keys.append(f"enc{i}_vdisp")
    acc = {k: [] for k in keys + enc_keys}
    off = 0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["q_mask"]
        mu, _, sig = model(batch)
        acc["mu"].append(mu[m].cpu().numpy()); acc["y"].append(batch["q_val"][m].cpu().numpy())
        acc["rid"].append(_rid(batch, off).cpu().numpy()); off += m.shape[0]
        if levy:
            for k in ("Lambda", "U", "trSigmaV", "sigma"):
                acc[k].append(sig[k][m].cpu().numpy())
            with torch.enable_grad():
                pr = L.levy_projected(model, batch)
        else:
            for k in ("partition", "vdisp", "sqrtDZ"):
                acc[k].append(sig[k][m].cpu().numpy())
            with torch.enable_grad():
                pr = softmax_projected(model, batch, dot=False)
        assert torch.allclose(pr["mu"], mu, atol=1e-4, rtol=1e-3), "projected path disagrees with forward"
        for k in ("Dg", "sigma_g"):
            acc[k].append(pr[k][m].cpu().numpy())
        # encoder-layer signals -> query, with the decode layer's token weights
        if tb:
            enc = model.encode(batch)                       # refreshes every block's last_sig
            qf = model.tfour(batch["q_time"]) + model.var_emb(batch["q_var"])
            W = model.token_weights(qf, enc, batch["obs_mask"])
            for i, b in tb:
                for k in ENC_KEYS + (("vdisp",) if b.kind == "cos" else ()):
                    if f"enc{i}_{k}" not in acc:
                        continue
                    acc[f"enc{i}_{k}"].append(R3.propagate(W, b.last_sig[k], batch["obs_mask"])[m].cpu().numpy())
    d = {k: np.concatenate(v) for k, v in acc.items()}
    d["sqrt_Dg"] = np.sqrt(np.maximum(d["Dg"], 0))
    if levy:
        d["sqrt_trSigmaV"] = np.sqrt(np.maximum(d["trSigmaV"], 0)); d["sqrt_U"] = np.sqrt(np.maximum(d["U"], 0))
    else:
        d["sqrt_vdisp"] = np.sqrt(np.maximum(d["vdisp"], 0))
    for i, b in tb:
        for sfx in ("", "_noself"):
            d[f"enc{i}_U{sfx}"] = 1.0 / np.maximum(d[f"enc{i}_Lambda{sfx}"], 1e-12)
    return d


@torch.no_grad()
def forward_wallclock(model, dl, device, reps=3):
    model.eval()
    batches = [{k: v.to(device) for k, v in b.items()} for b in dl]
    for b in batches[:2]:
        model(b)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.time()
        for b in batches:
            model(b)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        ts.append(time.time() - t0)
    return float(np.median(ts))


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def hcp_for_signals(dv, dt, registry, A):
    return {name: R3.hcp_block(dv[name], dv["mu"], dv["y"], dv["rid"], dt[name], dt["mu"], dt["y"], dt["rid"], A, pos)
            for name, pos in registry.items() if name in dv and name in dt}


def enc_rankers(dv, dt, A, enc_names):
    """Encoder-layer signals carried to the query, scored as rankers (and fully)."""
    stream = stream_of(dv, dt)
    reg = {}
    for n in enc_names:
        if n.endswith("_U") or n.endswith("_U_noself") or n.endswith("_trSigmaV") or n.endswith("_vdisp"):
            reg[n] = False
        elif n.endswith("_sigma"):
            reg[n] = True
    S = score_signals(stream, dv, dt, reg, A, ~A)
    H = hcp_for_signals(dv, dt, reg, A)
    for n in S:
        S[n]["conformal_hcp"] = H[n]
    return S


def extended_scale(dv, dt, A, enc_U_names):
    """s^2 = a Dg + b U + c + sum_l b_l U_l  (K3b). U = 1/Lambda of the decode layer
    for Levy arms, 1/Z (partition) for the cosine control."""
    Ukey = "U" if "U" in dv else "partition"
    names = ["Dg", Ukey] + list(enc_U_names)
    parts_v = [dv[n] for n in names]; parts_t = [dt[n] for n in names]
    fit = R3.fit_decomp_multi(parts_v, dv["mu"], dv["y"])
    s_t = R3.decomp_multi_apply(fit, parts_t)
    card = L.scorecard_scale(stream_of(dv, dt), "decomp_multi[" + ",".join(names) + "]", None, s_t, A, ~A)
    card["fit"] = fit; card["terms"] = names
    card["weights_rel"] = {n: float(w / max(sum(fit["w"]) + fit["c"], 1e-12)) for n, w in zip(names, fit["w"])}
    card["conformal_hcp"] = R3.hcp_block_scale(R3.fit_decomp_multi, R3.decomp_multi_apply,
                                               parts_v, dv["mu"], dv["y"], dv["rid"], parts_t, dt["mu"], dt["y"], dt["rid"], A)
    return card


def decomp_hcp(dv, dt, A):
    """HCP conformal for the paper's decomposition scale s^2 = a Dg + b U + c."""
    fit_fn = lambda parts, mu, y: R3.fit_decomp_multi(parts, mu, y)
    return R3.hcp_block_scale(fit_fn, R3.decomp_multi_apply, [dv["Dg"], dv["U"]], dv["mu"], dv["y"], dv["rid"],
                              [dt["Dg"], dt["U"]], dt["mu"], dt["y"], dt["rid"], A)


# ---------------------------------------------------------------------------
# main run
# ---------------------------------------------------------------------------
def run_arm(args, arm, C, data):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te, va_dl, te_dl, n_vars = data
    t0 = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = build_arm(arm, n_vars, CFG).to(device)
    R = {"dataset": args.dataset, "seed": args.seed, "arm": arm, "enc_kinds": list(ARMS[arm][0]), "dec_kind": ARMS[arm][1],
         "fingerprint": FINGERPRINT, "constants": C, "fast": bool(args.fast), "n_params": n_params(model),
         "n_val_records": len(va), "n_test_records": len(te)}
    R["val_mse"] = train(model, tr, va, C["epochs"], C["bs"], C["lr"], device, f"{arm}{args.seed}")
    dv, dt = collect(model, va_dl, device), collect(model, te_dl, device)
    R["test_mae"] = float(np.abs(dt["y"] - dt["mu"]).mean())
    R["forward_seconds_test"] = forward_wallclock(model, te_dl, device)
    levy = model.dec_kind == "levy"
    A, B = L.record_split(dv["rid"], args.seed)
    R["split_AB"] = {"n_A": int(A.sum()), "n_B": int(B.sum()), "n_val": int(len(A)), "n_test": int(len(dt["y"]))}
    stream = stream_of(dv, dt)
    reg = LEVY_SIGNALS if levy else SOFT_SIGNALS
    S = score_signals(stream, dv, dt, reg, A, B)
    H = hcp_for_signals(dv, dt, reg, A)
    for n in S:
        S[n]["conformal_hcp"] = H[n]
    if levy:
        S.update(decomposition_scales(stream, dv, dt, A, B))
        S["decomp[Dg,U]"]["conformal_hcp"] = decomp_hcp(dv, dt, A)
    R["scores"] = S
    enc_names = sorted(k for k in dv if k.startswith("enc"))
    R["enc_signals"] = enc_rankers(dv, dt, A, enc_names)
    enc_U = [n for n in enc_names if n.endswith("_U")]
    enc_U_ns = [n for n in enc_names if n.endswith("_U_noself")]
    R["extended_scale"] = {"self": extended_scale(dv, dt, A, enc_U) if enc_U else None,
                           "noself": extended_scale(dv, dt, A, enc_U_ns) if enc_U_ns else None}
    if levy:
        R["lambda_quantiles_test"] = {str(q): float(np.quantile(dt["Lambda"], q)) for q in (0, .01, .05, .5, .95, 1)}
        R["thinning"] = R3.thinning_depth(model, te_dl, device, tuple(C["thinning_pis"]), C["thinning_draws"], args.seed,
                                          max_batches=3 if args.fast else None)
    R["minutes"] = round((time.time() - t0) / 60, 2)
    tag = f"rev3_{args.dataset}_{arm}_seed{args.seed}" + ("_fast" if args.fast else "")
    json.dump(R, open(os.path.join(args.out_dir, tag + ".json"), "w"), indent=1)
    arrays = {f"val/{k}": np.asarray(v) for k, v in dv.items()}
    arrays.update({f"test/{k}": np.asarray(v) for k, v in dt.items()})
    arrays["split_A"] = A
    np.savez_compressed(os.path.join(args.out_dir, tag + "_arrays.npz"), **arrays)
    dg = S["Dg"]
    print(f"REV3_{args.dataset.upper()}_{arm}_SEED{args.seed}_DONE ({R['minutes']} min) MAE {R['test_mae']:.4f} "
          f"Dg AUSE {dg['ause']:.3f} width@90(hcp) {dg['conformal_hcp']['AB']['conf@90']['median_width']:.3f} "
          f"fingerprint {FINGERPRINT}", flush=True)
    del model
    return R


def run(args):
    C = dict(CONST)
    if args.fast:
        C.update(epochs=1, bs=16)
    arms = ["A1", "A2", "C1"] if args.arm == "all" else [args.arm]
    if "K5" in arms and args.dataset not in ("physionet", "synth"):
        raise SystemExit("K5 is declared for PhysioNet only")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    data = make_data(args.dataset, args.seed, C["bs"])
    for arm in arms:
        run_arm(args, arm, C, data)


# ---------------------------------------------------------------------------
# selftests (no data, no GPU)
# ---------------------------------------------------------------------------
def selftest():
    torch.manual_seed(0); np.random.seed(0)
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
        ok = ok and bool(cond)
    n_vars, B, n, m = 6, 3, 40, 7
    batch = {"obs_time": torch.rand(B, n), "obs_var": torch.randint(0, n_vars, (B, n)),
             "obs_val": torch.randn(B, n), "obs_mask": torch.rand(B, n) < 0.9,
             "q_time": torch.rand(B, m), "q_var": torch.randint(0, n_vars, (B, m)),
             "q_val": torch.randn(B, m), "q_mask": torch.rand(B, m) < 0.8}
    batch["obs_mask"][:, 0] = True

    # T1: the Levy layer in self-attention mode is the same code path as the decode layer
    torch.manual_seed(1)
    A1 = build_arm("A1", n_vars, CFG).eval()
    blk = A1.blocks[0]
    with torch.no_grad():
        x = (A1.val_in(batch["obs_val"].unsqueeze(-1)) + A1.tfour(batch["obs_time"]) + A1.var_emb(batch["obs_var"]))
        h = blk.norm1(x)
        a1, s1 = blk.attn(h, batch["obs_time"], h, batch["obs_time"], key_mask=batch["obs_mask"])
        a2, s2 = blk.attn.forward(q_feat=h, q_time=batch["obs_time"], k_feat=h, k_time=batch["obs_time"],
                                  v_feat=h, key_mask=batch["obs_mask"])
        mu, _, _ = A1(batch)
    check("T1a self-attention call == explicit (q=k=v) call", torch.allclose(a1, a2) and torch.allclose(s1["Lambda"], s2["Lambda"]))
    check("T1b A1 forward finite, blocks store per-token signals",
          bool(torch.isfinite(mu).all()) and all(b.last_sig is not None and b.last_sig["Lambda"].shape == (B, n) for _, b in A1.time_blocks()))
    check("T1c Lambda_noself < Lambda on every real token",
          all(bool((b.last_sig["Lambda_noself"] < b.last_sig["Lambda"])[batch["obs_mask"]].all()) for _, b in A1.time_blocks()))
    # the propagated encoder read-out equals the decode read-out when both layers share one key set and kernel: sanity only
    with torch.enable_grad():
        pr = L.levy_projected(A1, batch)
    check("T1d projected path on A1 == forward mu", torch.allclose(pr["mu"], mu, atol=1e-5), f"max|d|={float((pr['mu']-mu).abs().max()):.2e}")

    # T2: thinning identity at the first Levy layer
    #   (i) frozen keys: the layer with a thinned key mask equals the subset sum tau * sum_{i in R} kappa_i  (1e-6)
    #   (ii) E_R[Lambda^R_noself] = pi * Lambda_noself with frozen keys, Monte Carlo (400 draws, 2%)
    #   (iii) re-encoded == frozen at the first block, since nothing upstream is re-encoded
    with torch.no_grad():
        att = blk.attn
        q = att._fold(att.q_proj(h)); k = att._fold(att.k_proj(h))
        kappa = torch.exp(att.xi * torch.bmm(torch.nn.functional.normalize(q, dim=-1),
                                             torch.nn.functional.normalize(k, dim=-1).transpose(1, 2)))  # (BH,n,n)
        gen = torch.Generator().manual_seed(3)
        pi = 0.6
        maxd, ratios, ratios_self = 0.0, [], []
        for d in range(1000):
            keep = (torch.rand(B, n, generator=gen) < pi) & batch["obs_mask"]
            _, sl = att(h, batch["obs_time"], h, batch["obs_time"], key_mask=keep)
            kk = keep.repeat_interleave(att.h, 0).unsqueeze(1).to(kappa.dtype)
            subset = (att.tau * (kappa * kk).sum(-1)).reshape(B, att.h, n).mean(1)
            maxd = max(maxd, float((sl["Lambda"] - subset).abs().max() / subset.abs().max()))
            diag = blk.self_term(h)
            ratios.append(((sl["Lambda"] - att.tau * diag) / (pi * (s1["Lambda"] - att.tau * diag)))[keep][:, None])
            ratios_self.append((sl["Lambda"] / (pi * s1["Lambda"]))[keep][:, None])
        r = torch.cat(ratios).mean().item(); rs = torch.cat(ratios_self).mean().item()
    check("T2a frozen keys: masked layer == subset sum tau*sum_{i in R} kappa_i (rel 1e-6)", maxd < 1e-5, f"max rel dev {maxd:.1e}")
    check("T2b frozen keys: E[Lambda^R_noself] == pi Lambda_noself (1000 draws, 1%)", abs(r - 1) < 0.01, f"ratio={r:.4f}")
    check("T2c with the self term the frozen ratio sits ABOVE 1 by (1-pi) kappa_ii/Lambda, as stated", rs > 1.0, f"ratio={rs:.4f}")
    th = R3.thinning_depth(A1, [batch], "cpu", pis=(0.6,), draws=30, seed=1)
    e0 = th["0.6"]
    check("T2d first block: re-encoded ratio == frozen ratio (same draws)", abs(e0["enc0/reenc"]["mean_ratio"] - e0["enc0/frozen"]["mean_ratio"]) < 1e-5,
          f"reenc {e0['enc0/reenc']['mean_ratio']:.4f} frozen {e0['enc0/frozen']['mean_ratio']:.4f}")
    check("T2e deeper blocks and decode: re-encoded ratios finite; frozen decode ratio near 1",
          all(np.isfinite(v["mean_ratio"]) for v in e0.values()) and abs(e0["dec/frozen"]["mean_ratio"] - 1) < 0.1,
          str({k: round(v["mean_ratio"], 3) for k, v in e0.items() if not k.endswith("noself")}))

    # T3: propagation weights sum to one; point mass reduces to the token's own signal
    with torch.no_grad():
        enc = A1.encode(batch)
        qf = A1.tfour(batch["q_time"]) + A1.var_emb(batch["q_var"])
        W = A1.token_weights(qf, enc, batch["obs_mask"])
        sums = W.sum(-1)
        masked_zero = bool((W[~batch["obs_mask"].unsqueeze(1).expand_as(W)].abs().max() < 1e-7))
        ones = torch.ones(B, n)
        prop_ones = R3.propagate(W, ones, batch["obs_mask"])
        # point mass on token j
        Wp = torch.zeros(B, m, n); Wp[:, :, 2] = 1.0
        sig_tok = torch.rand(B, n)
        prop_p = R3.propagate(Wp, sig_tok, torch.ones(B, n, dtype=torch.bool))
    check("T3a token weights sum to one per query and vanish on padded tokens", torch.allclose(sums, torch.ones_like(sums), atol=1e-5) and masked_zero)
    check("T3b propagate(ones) == 1 and a point mass returns the token's own signal",
          torch.allclose(prop_ones, torch.ones_like(prop_ones), atol=1e-5) and torch.allclose(prop_p, sig_tok[:, 2:3].expand(B, m)))
    # for the Levy decode the token weights equal kappa_i / sum kappa (per head, then head mean)
    with torch.no_grad():
        dec = A1.dec
        q = dec._fold(dec.q_proj(qf)); k = dec._fold(dec.k_proj(enc))
        kap = torch.exp(dec.xi * torch.bmm(torch.nn.functional.normalize(q, dim=-1), torch.nn.functional.normalize(k, dim=-1).transpose(1, 2)))
        kap = kap * batch["obs_mask"].repeat_interleave(dec.h, 0).unsqueeze(1)
        W2 = (kap / kap.sum(-1, keepdim=True)).reshape(B, dec.h, m, n).mean(1)
    check("T3c decode token weights == kappa_i / sum_j kappa_j (the Levy per-token mass)", torch.allclose(W, W2, atol=1e-6))

    # T4: A0 reproduces PilotModel bit-for-bit; C1 is a cosine control throughout
    torch.manual_seed(7); ref = PilotModel(n_vars, **CFG).eval()
    torch.manual_seed(7); a0 = build_arm("A0", n_vars, CFG).eval()
    with torch.no_grad():
        mu_r, _, s_r = ref(batch); mu_0, _, s_0 = a0(batch)
    same_params = all(torch.equal(p, q) for p, q in zip(ref.state_dict().values(), a0.state_dict().values()))
    check("T4a A0 == PilotModel: identical parameters and identical forward (bitwise)",
          same_params and torch.equal(mu_r, mu_0) and torch.equal(s_r["Lambda"], s_0["Lambda"]))
    torch.manual_seed(8); c1 = build_arm("C1", n_vars, CFG).eval()
    with torch.no_grad():
        mu_c, _, s_c = c1(batch)
    check("T4b C1: cosine control in every block and the decode, finite forward with the control read-outs",
          all(b.kind == "cos" for _, b in c1.time_blocks()) and isinstance(c1.dec, L.SoftmaxTimeAttentionX)
          and bool(torch.isfinite(mu_c).all()) and "sqrtDZ" in s_c and all("vdisp" in b.last_sig for _, b in c1.time_blocks()))
    torch.manual_seed(9); k5 = build_arm("K5", n_vars, CFG)
    check("T4c K5 grid is 32x16", k5.dec.Lt == 32 and k5.dec.Lv == 16 and len(k5.time_blocks()) == 0)
    torch.manual_seed(9); a2 = build_arm("A2", n_vars, CFG)
    check("T4d A2 has one Levy block, the last", [i for i, _ in a2.time_blocks()] == [2])
    with torch.enable_grad():
        prc = softmax_projected(c1, batch, dot=False)
    check("T4e projected path on C1 == forward mu", torch.allclose(prc["mu"], mu_c, atol=1e-5))

    # T5: HCP quantile equals split conformal at one target per record; multi-term fit recovers an additive truth
    rng = np.random.RandomState(0)
    Rc = rng.rand(500); rc = np.arange(500)
    check("T5a HCP == split conformal at N_k = 1", all(R3.hcp_q(Rc, rc, a) == L.conformal_q(Rc, a) for a in L.ALPHAS))
    N = 30000; mu_v = rng.randn(N)
    D = np.exp(rng.randn(N)); U = np.exp(rng.randn(N)); U1 = np.exp(rng.randn(N))
    s_true = np.sqrt(0.5 * D + 0.3 * U + 0.2 * U1 + 0.1); y = mu_v + s_true * rng.randn(N)
    fit = R3.fit_decomp_multi([D, U, U1], mu_v, y)
    s_fit = R3.decomp_multi_apply(fit, [D, U, U1])
    check("T5b multi-term decomposition fit tracks the true scale (corr > 0.98)", L.pearson(s_fit, s_true) > 0.98, f"corr={L.pearson(s_fit, s_true):.4f}")
    fit0 = R3.fit_decomp_multi([D, U], mu_v, mu_v + np.sqrt(0.5 * D + 0.1) * rng.randn(N))
    check("T5c a term absent from the truth gets ~zero weight", fit0["w"][1] / fit0["w"][0] < 0.05, f"b/a={fit0['w'][1]/fit0['w'][0]:.4f}")

    print("SELFTEST", "PASSED" if ok else "FAILED", "| fingerprint", FINGERPRINT, flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["physionet", "ushcn", "synth"], default="physionet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", choices=["A1", "A2", "C1", "K5", "all"], default="all")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--fast", action="store_true", help="synthetic smoke run (forces --dataset synth)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.fast:
        args.dataset = "synth"
    os.makedirs(args.out_dir, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
