"""run_conf4_softscale.py -- the DECLARED_SOFTSCALE test (protocol in
DECLARED_SOFTSCALE.md; criteria fixed before any run).

Question: does the softmax analog of the Levy scale,
    sigma_soft = sqrt(vdisp * partition) = sqrt(vdisp / Lambda_soft),
computed for free from a matched softmax-trained trunk, reproduce the
HARDENING result (analytic scale + PID beats the width-matched fixed-score
frontier on every shifted stream)?  Both sides run in THIS harness:
  levy side : frozen ens_s{k}.pt, arms F(a'), T_PID, B_sigma, BP_sigma_PID
  soft side : new soft_s{k}.pt,  arms F(a'), T_PID, B_sigma(=sigma_soft),
              BP_sigma_PID(=sigma_soft+PID), S_ent, S_part
Each side is scored against ITS OWN frontier at its own width (the accuracy
control).  1 mean pass per model per record; no sampling arms.

MODES
    --selftest                          (must pass before any paid run)
    --train --seed k                    -> soft_s{k}.pt (matched recipe)
    --stream {C0,C1,C2,C4} --seed k     -> results_conf4_<stream>_seed<k>.json
    --summarize                         -> SOFTSCALE_SUMMARY.json + verdict
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_conf_stream import (  # noqa: E402
    GAMMA0, WINDOW, FRAC_BASE,
    rolling, conformal_quantile, zscore_pool,
    load_model, checkpoint_for, _find_asset, _add_pilot_to_path,
)
from run_conf2_stream import (  # noqa: E402
    ALPHA, ALPHA_GRID, T_STEPS, SHIFT_AT, BURN_IN, D_MIN_EFFECT,
    stream_plan2, pack_record2, metrics2, frontier_at,
)
from run_conf3_hardening import (  # noqa: E402
    Arm3, Step3, run_arm3, build_inits3, flatten3, fit_signal_scale,
    _synth3, _synth3_val,
)

# =====================================================================
# 1. DECLARED CONSTANTS  (DECLARED_SOFTSCALE.md; fixed before any run)
# =====================================================================
CFG_SOFT = dict(dim=128, enc_layers=3, heads=4, variant="softmax")
TRAIN_EPOCHS, TRAIN_BS, TRAIN_LR, TRAIN_FRAC = 60, 64, 3e-4, 0.3   # run_cohort_full5
TORCH_SEED_BASE = 100          # soft_s{k}: torch/np seed 100+k, data split seed 0
STREAMS4 = ("C0", "C1", "C2", "C4")
PARITY_TOL = 1.10              # K-LEVY guard: soft val MAE <= 1.10 x levy val MAE
K_GENERAL_FACTOR = 1.5
K_LEVY_FACTOR = 3.0

_CONST4 = json.dumps(dict(CFG_SOFT=CFG_SOFT, TRAIN_EPOCHS=TRAIN_EPOCHS,
                          TRAIN_BS=TRAIN_BS, TRAIN_LR=TRAIN_LR,
                          TRAIN_FRAC=TRAIN_FRAC, TORCH_SEED_BASE=TORCH_SEED_BASE,
                          PARITY_TOL=PARITY_TOL, K_GENERAL_FACTOR=K_GENERAL_FACTOR,
                          K_LEVY_FACTOR=K_LEVY_FACTOR, GAMMA0=GAMMA0, ALPHA=ALPHA,
                          ALPHA_GRID=ALPHA_GRID, T_STEPS=T_STEPS, SHIFT_AT=SHIFT_AT,
                          BURN_IN=BURN_IN), sort_keys=True)
FINGERPRINT4 = hashlib.sha256(_CONST4.encode()).hexdigest()[:12]

ARMS_BASE = ([Arm3(f"F_a{int(a*100):02d}", "none", "aci", a, frontier=True)
              for a in ALPHA_GRID] +
             [Arm3("T_PID", "none", "pid"),
              Arm3("B_sigma", "sigma", "aci"),
              Arm3("BP_sigma_PID", "sigma", "pid")])
ARMS_SOFT = ARMS_BASE + [Arm3("S_ent", "ent", "aci"),
                         Arm3("S_part", "part", "aci")]


# =====================================================================
# 2. ARM RUNNER  (run_all_arms3 with an explicit arm list / frontier)
# =====================================================================
def run_all_arms4(steps, inits, arms) -> dict:
    frontier_names = [a.name for a in arms if a.frontier]
    out = {"arms": {}, "traces": {}}
    for arm in arms:
        if arm.scale != "none" and arm.scale not in steps[0].scales:
            out["arms"][arm.name] = {"skipped": f"no scale {arm.scale}"}
            continue
        r = run_arm3(arm, steps, inits[arm.name])
        out["arms"][arm.name] = metrics2(r)
        out["traces"][arm.name] = {
            "coverage_roll_every_10": [None if np.isnan(v) else float(v)
                                       for v in (1.0 - rolling(r["err"], WINDOW))[::10]]}
    pts = [(out["arms"][n]["width_mean"], out["arms"][n]["excess_debt"])
           for n in frontier_names]
    out["frontier_points"] = [{"arm": n, "width": p[0], "excess_debt": p[1]}
                              for n, p in zip(frontier_names, pts)]
    out["frontier_eval"] = {}
    for arm in arms:
        if arm.frontier or "skipped" in out["arms"][arm.name]:
            continue
        m = out["arms"][arm.name]
        f = frontier_at(pts, m["width_mean"])
        if f is None:
            why = "width outside the frontier hull"
        elif f < D_MIN_EFFECT:
            why = f"frontier excess debt {f:.3f} < D_min {D_MIN_EFFECT}"
        else:
            why = None
        out["frontier_eval"][arm.name] = {
            "width": m["width_mean"], "debt": m["excess_debt"], "debt_frontier": f,
            "ratio": None if (f is None or f <= 0) else m["excess_debt"] / f,
            "scorable": why is None, "not_scorable_reason": why}
    return out


# =====================================================================
# 3. SIGNALS: one mean pass per model
# =====================================================================
def soft_sigma_np(sig, i, m):
    """sigma_soft = sqrt(vdisp * partition) per query (numpy, float64)."""
    g = lambda x: x[i][m].float().cpu().numpy().astype(np.float64)
    vd = np.clip(g(sig["vdisp"]), 0.0, None)
    pt = np.clip(g(sig["partition"]), 0.0, None)
    return np.sqrt(vd * pt)


def forward_stream4(model, packs, device, bs, soft: bool):
    """Single mean pass -> list[Step3] with raw analytic signals only."""
    import torch
    steps, t0 = [], time.perf_counter()
    for lo in range(0, len(packs), bs):
        chunk = packs[lo:lo + bs]
        batch = {k: torch.stack([p[k] for p in chunk]).to(device) for k in chunk[0]}
        qm = batch["q_mask"]
        with torch.no_grad():
            model.eval()
            if hasattr(model.dec, "mode"):
                model.dec.mode = "mean"
            mu, _, sig = model(batch)
        for i in range(qm.shape[0]):
            m = qm[i]
            g = lambda x: x[i][m].float().cpu().numpy().astype(np.float64)
            if soft:
                raw = {"sigma": soft_sigma_np(sig, i, m),
                       "ent": g(sig["entropy"]), "part": g(sig["partition"])}
            else:
                raw = {"sigma": g(sig["sigma"])}
            steps.append(Step3(mu=g(mu), y=g(batch["q_val"]), raw=raw))
    return steps, time.perf_counter() - t0


def attach_scales4(steps, sigma_ab, calib):
    """sigma: raw affine fit (run_crps.fit_scale), identical procedure both
    sides; other keys: centered zoo fit (fit_signal_scale)."""
    a0, b0 = sigma_ab
    for st in steps:
        st.scales = {"sigma": np.maximum(a0 * st.raw["sigma"] + b0, 1e-6)}
        for k, (m, sd, a, b) in calib.items():
            st.scales[k] = np.maximum(a * (st.raw[k] - m) / sd + b, 1e-6)


def packs_hash(packs) -> str:
    h = hashlib.sha256()
    for p in packs:
        for k in sorted(p):
            h.update(k.encode())
            h.update(np.ascontiguousarray(p[k].cpu().numpy()).tobytes())
    return h.hexdigest()[:16]


# =====================================================================
# 4. TRAINING the softmax controls (matched recipe)
# =====================================================================
def soft_ckpt_for(seed: int, assets_dir):
    return _find_asset(f"soft_s{seed}.pt", assets_dir)


def train_soft(args) -> str:
    import torch
    _add_pilot_to_path(args.pilot_dir)
    from data_physionet import load_all, InterpolationDataset, VARS
    from model import PilotModel
    from train_pilot import train

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    k = args.seed
    torch.manual_seed(TORCH_SEED_BASE + k)
    np.random.seed(TORCH_SEED_BASE + k)
    splits, mean, std = load_all(seed=0)                    # data split seed 0
    if args.fast:
        for key in splits:
            splits[key] = splits[key][:200]
    mk = lambda recs, res: InterpolationDataset(recs, mean, std,
                                                target_frac=TRAIN_FRAC, seed=0,
                                                resample_each_epoch=res)
    tr, va = mk(splits["train"], True), mk(splits["val"], False)
    model = PilotModel(len(VARS), **CFG_SOFT).to(device)
    epochs = 3 if args.fast else TRAIN_EPOCHS
    t0 = time.time()
    best = train(model, tr, va, epochs, TRAIN_BS, TRAIN_LR, device, f"soft{k}")
    mins = (time.time() - t0) / 60
    fn = f"soft_s{k}.pt"
    torch.save(model.state_dict(), fn)
    json.dump({"seed": k, "torch_seed": TORCH_SEED_BASE + k, "val_mse": best,
               "minutes": mins, "cfg": CFG_SOFT, "fingerprint": FINGERPRINT4},
              open(f"soft_s{k}_train.json", "w"))
    print(f"SOFT_TRAIN_SEED{k}_DONE val_mse {best:.4f} ({mins:.1f} min) -> {fn}",
          flush=True)
    return fn


def load_soft_model(ckpt: str, n_vars: int, device):
    import torch
    from model import PilotModel
    m = PilotModel(n_vars, **CFG_SOFT).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# =====================================================================
# 5. ONE STREAM x ONE SEED  (both models, same packs)
# =====================================================================
def side_pipeline(tag, model, val_packs, packs, device, bs, seed):
    """validation calibration + stream forward + arms for one model."""
    from run_crps import fit_scale
    soft = tag == "soft"
    arms = ARMS_SOFT if soft else ARMS_BASE

    val_steps, vsec = forward_stream4(model, val_packs, device, bs, soft)
    mu_v = np.concatenate([s.mu for s in val_steps])
    y_v = np.concatenate([s.y for s in val_steps])
    sig_v = np.concatenate([s.raw["sigma"] for s in val_steps])
    val_mae = float(np.abs(mu_v - y_v).mean())
    a0, b0 = fit_scale(sig_v, mu_v, y_v)
    print(f"  [{tag}] val MAE {val_mae:.4f}  sigma fit a={a0:.4f} b={b0:.4f} "
          f"({vsec:.0f}s)", flush=True)
    calib = {}
    if soft:
        rng = np.random.RandomState(4646 + seed)
        for k in ("ent", "part"):
            sv = np.concatenate([s.raw[k] for s in val_steps])
            calib[k] = fit_signal_scale(sv, mu_v, y_v, rng)
            print(f"  [{tag}] fit {k}: m {calib[k][0]:.4g} sd {calib[k][1]:.4g} "
                  f"a {calib[k][2]:.4f} b {calib[k][3]:.4f}", flush=True)
    attach_scales4(val_steps, (a0, b0), calib)
    inits = build_inits3(flatten3(val_steps), arms)

    steps, psec = forward_stream4(model, packs, device, bs, soft)
    attach_scales4(steps, (a0, b0), calib)
    print(f"  [{tag}] {len(steps)} record-steps forwarded ({psec:.0f}s)", flush=True)
    res = run_all_arms4(steps, inits, arms)
    res["val_mae"] = val_mae
    res["sigma_ab"] = [a0, b0]
    res["signal_calib"] = {k: list(v) for k, v in calib.items()}
    res["warm_starts"] = inits
    return res, arms


def run_stream4(args) -> dict:
    import torch

    pilot = _add_pilot_to_path(args.pilot_dir)
    print(f"pilot_e2: {pilot}", flush=True)
    from data_physionet import load_all, VARS
    from run_cohort import load_setb

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    splits, mean, std = load_all(seed=0)

    ckpt_l = args.ckpt or checkpoint_for(args.seed, args.assets)
    model_l = load_model(ckpt_l, len(VARS), device)
    ckpt_s = args.soft_ckpt or soft_ckpt_for(args.seed, args.assets)
    if ckpt_s is None:
        raise SystemExit(f"no softmax checkpoint soft_s{args.seed}.pt "
                         f"(run --train --seed {args.seed} first)")
    model_s = load_soft_model(ckpt_s, len(VARS), device)
    print(f"levy: {ckpt_l}\nsoft: {ckpt_s}\ndevice: {device}", flush=True)

    # ---- shared packs (matched-pack identity is by construction; hashed) ---
    val_pool = zscore_pool(splits["val"], mean, std)
    val_packs = [pack_record2(r, FRAC_BASE, None, None,
                              np.random.RandomState(9000 + args.seed + i))
                 for i, r in enumerate(val_pool)]
    pool = load_setb(mean, std)
    plan, meta = stream_plan2(args.stream, pool, args.T, args.seed, len(VARS))
    rng = np.random.RandomState(60000 + 97 * args.seed)
    packs = [pack_record2(rec, f, d, tr, rng) for rec, f, d, tr in plan]
    ph = packs_hash(packs)
    print(f"stream packs hash {ph} ({len(packs)} steps)", flush=True)

    res_l, arms_l = side_pipeline("levy", model_l, val_packs, packs, device,
                                  args.bs, args.seed)
    res_s, arms_s = side_pipeline("soft", model_s, val_packs, packs, device,
                                  args.bs, args.seed)

    out = {"protocol": "SOFTSCALE", "fingerprint": FINGERPRINT4,
           "stream": args.stream, "seed": args.seed, "T": len(packs),
           "shift_at": SHIFT_AT, "burn_in": BURN_IN,
           "checkpoint_levy": ckpt_l, "checkpoint_soft": ckpt_s,
           "packs_hash": ph, "stream_meta": meta,
           "constants": json.loads(_CONST4),
           "levy": res_l, "soft": res_s}
    fn = f"results_conf4_{args.stream}_seed{args.seed}.json"
    json.dump(out, open(fn, "w"), indent=2)
    for tag, arms in (("levy", arms_l), ("soft", arms_s)):
        print_table4(out, tag, arms)
    print(f"CONF4_{args.stream}_SEED{args.seed}_DONE -> {fn}", flush=True)
    return out


def print_table4(out, tag, arms):
    blk = out[tag]
    print(f"\n--- {out['stream']} seed {out['seed']} [{tag}] "
          f"val MAE {blk['val_mae']:.4f} ---")
    hdr = f"{'arm':14s} {'cov':>7s} {'width':>8s} {'exc_debt':>9s} {'fr.ratio':>9s}"
    print(hdr); print("-" * len(hdr))
    for arm in arms:
        m = blk["arms"].get(arm.name, {})
        if "skipped" in m:
            print(f"{arm.name:14s}   skipped ({m['skipped']})"); continue
        fe = blk["frontier_eval"].get(arm.name, {})
        r = fe.get("ratio")
        rs = "  --  " if arm.frontier else ("  n/a " if r is None else f"{r:7.3f}")
        print(f"{arm.name:14s} {m['coverage']:7.4f} {m['width_mean']:8.4f} "
              f"{m['excess_debt']:9.3f} {rs:>9s}")
    print()


# =====================================================================
# 6. SUMMARIZE + declared criteria
# =====================================================================
def _agg(R, st, tag, arm):
    seeds = sorted(R[st])
    rows = [R[st][s][tag]["arms"].get(arm, {}) for s in seeds]
    if any(("skipped" in r) or not r for r in rows):
        return None
    fe = [R[st][s][tag]["frontier_eval"].get(arm, {}) for s in seeds]
    ratios = [f.get("ratio") for f in fe]
    good = [r for r in ratios if r is not None]
    return {"cov": float(np.mean([r["coverage"] for r in rows])),
            "width": float(np.mean([r["width_mean"] for r in rows])),
            "excess_debt": [float(np.mean([r["excess_debt"] for r in rows])),
                            float(np.std([r["excess_debt"] for r in rows]))],
            "frontier_ratios": ratios,
            "n_scorable": len(good),
            "n_ratio_lt1": sum(1 for r in good if r < 1.0),
            "mean_ratio": (float(np.mean(good)) if good else None),
            "median_ratio": (float(np.median(good)) if good else None)}


def summarize(_a=None):
    R = {}
    for fn in sorted(glob.glob("results_conf4_*_seed*.json")):
        d = json.load(open(fn))
        if d["fingerprint"] != FINGERPRINT4:
            raise SystemExit(f"{fn}: fingerprint {d['fingerprint']} != {FINGERPRINT4}")
        R.setdefault(d["stream"], {})[d["seed"]] = d
    if not R:
        raise SystemExit("no results_conf4_*.json here")
    S = {"fingerprint": FINGERPRINT4, "streams": {}, "parity": {}}

    maes_l = [R[st][s]["levy"]["val_mae"] for st in R for s in R[st]]
    maes_s = [R[st][s]["soft"]["val_mae"] for st in R for s in R[st]]
    par = float(np.mean(maes_s) / np.mean(maes_l))
    S["parity"] = {"levy_val_mae": float(np.mean(maes_l)),
                   "soft_val_mae": float(np.mean(maes_s)),
                   "ratio_soft_over_levy": par, "guard": par <= PARITY_TOL}
    print(f"predictive parity: soft/levy val MAE = {par:.3f} "
          f"(guard <= {PARITY_TOL}: {'OK' if par <= PARITY_TOL else 'FAIL'})")

    shifted = [st for st in ("C1", "C2", "C4") if st in R]
    verdict_bits = {"general": 0, "levy": 0, "regression": 0}
    for st in sorted(R):
        tab = {}
        for tag, arms in (("levy", ARMS_BASE), ("soft", ARMS_SOFT)):
            for arm in arms:
                if arm.frontier:
                    continue
                a = _agg(R, st, tag, arm.name)
                if a is not None:
                    tab[f"{tag}:{arm.name}"] = a
        S["streams"][st] = tab
        print(f"\n===== {st} ({len(R[st])}-seed) =====")
        hdr = (f"{'arm':22s} {'cov':>7s} {'width':>8s} {'exc_debt':>16s} "
               f"{'mean.r':>8s} {'med.r':>8s} {'<1':>5s}")
        print(hdr); print("-" * len(hdr))
        for name, v in tab.items():
            mr = "   --" if v["mean_ratio"] is None else f"{v['mean_ratio']:7.3f}"
            md = "   --" if v["median_ratio"] is None else f"{v['median_ratio']:7.3f}"
            print(f"{name:22s} {v['cov']:7.4f} {v['width']:8.4f} "
                  f"{v['excess_debt'][0]:7.3f}+-{v['excess_debt'][1]:<7.3f} "
                  f"{mr:>8s} {md:>8s} {v['n_ratio_lt1']}/{v['n_scorable']}")
        if st in shifted:
            L = tab.get("levy:BP_sigma_PID"); Sf = tab.get("soft:BP_sigma_PID")
            r_l = L and L["mean_ratio"]; r_s = Sf and Sf["mean_ratio"]
            if r_l is None or r_l >= 1.0:
                verdict_bits["regression"] += 1
            if r_s is not None and Sf["n_scorable"] >= 3 and \
               r_s <= max(1.0, K_GENERAL_FACTOR * (r_l if r_l else np.inf)):
                verdict_bits["general"] += 1
            levy_ok = r_l is not None and r_l < 1.0
            soft_bad = (r_s is None or Sf["n_scorable"] < 3 or r_s >= 1.0
                        or (r_l and r_s > K_LEVY_FACTOR * r_l))
            if levy_ok and soft_bad:
                verdict_bits["levy"] += 1

    n_sh = len(shifted)
    if verdict_bits["regression"] >= 2:
        verdict = "REGRESSION: BP_sigma_PID no longer beats its frontier in this harness; comparison moot"
    elif verdict_bits["general"] >= 2:
        verdict = "K-GENERAL: softmax analog reproduces the hardening; capability is attention-general; Levy-specific claim dies"
    elif verdict_bits["levy"] >= 2 and S["parity"]["guard"]:
        verdict = "K-LEVY: softmax analog fails where the Levy scale succeeds; the analytic Levy scale is load-bearing"
    elif verdict_bits["levy"] >= 2:
        verdict = "UNRESOLVED-ACC: K-LEVY pattern but parity guard failed (softmax trunks >10% worse)"
    else:
        verdict = "MIXED: no declared pattern reached 2 of the shifted streams; full table required in any paper"
    S["verdict_bits"] = verdict_bits
    S["n_shifted_streams"] = n_sh
    S["verdict"] = verdict
    json.dump(S, open("SOFTSCALE_SUMMARY.json", "w"), indent=2)
    print(f"\nVERDICT ({verdict_bits}, {n_sh} shifted streams): {verdict}")
    print("SUMMARY -> SOFTSCALE_SUMMARY.json")
    return S


# =====================================================================
# 7. SELFTEST  (DECLARED_SOFTSCALE.md section 3)
# =====================================================================
def _rand_pack(rng, n_vars=36, n=64, m=24, n_max=96, m_max=48):
    import torch
    g = torch.Generator().manual_seed(int(rng.randint(1 << 30)))
    p = {"obs_time": torch.rand(n_max, generator=g),
         "obs_var": torch.randint(0, n_vars, (n_max,), generator=g),
         "obs_val": torch.randn(n_max, generator=g),
         "obs_mask": torch.zeros(n_max, dtype=torch.bool),
         "q_time": torch.rand(m_max, generator=g),
         "q_var": torch.randint(0, n_vars, (m_max,), generator=g),
         "q_val": torch.randn(m_max, generator=g),
         "q_mask": torch.zeros(m_max, dtype=torch.bool)}
    p["obs_mask"][:n] = True
    p["q_mask"][:m] = True
    return p


def selftest4(args) -> int:
    import torch
    _add_pilot_to_path(args.pilot_dir)
    from model import PilotModel
    fails = []

    def check(name, cond, detail=""):
        print(f"  [{'ok ' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
        if not cond:
            fails.append(name)

    print(f"SOFTSCALE selftest  (fingerprint {FINGERPRINT4})\n")
    rng = np.random.RandomState(0)

    print("1. softmax signal path: partition/entropy/vdisp finite; sigma_soft usable")
    torch.manual_seed(7)
    n_vars = 36
    ms = PilotModel(n_vars, **CFG_SOFT)
    ml = PilotModel(n_vars, dim=128, enc_layers=3, heads=4, variant="levy",
                    eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
    packs = [_rand_pack(rng) for _ in range(6)]
    steps_s, _ = forward_stream4(ms, packs, "cpu", 3, soft=True)
    steps_l, _ = forward_stream4(ml, packs, "cpu", 3, soft=False)
    ss = np.concatenate([s.raw["sigma"] for s in steps_s])
    check("sigma_soft finite", bool(np.isfinite(ss).all()))
    check("sigma_soft positive", bool((ss > 0).all()), f"min {ss.min():.3g}")
    check("sigma_soft non-constant", float(np.std(ss)) > 1e-8,
          f"sd {np.std(ss):.3g}")
    for k in ("ent", "part"):
        v = np.concatenate([s.raw[k] for s in steps_s])
        check(f"{k} finite/non-constant",
              bool(np.isfinite(v).all()) and float(np.std(v)) > 1e-12)
    sl = np.concatenate([s.raw["sigma"] for s in steps_l])
    check("levy sigma path intact", bool(np.isfinite(sl).all() and (sl > 0).all()))
    check("levy/soft mu on identical packs, same query count",
          len(np.concatenate([s.mu for s in steps_l])) ==
          len(np.concatenate([s.mu for s in steps_s])))

    print("\n2. harness on synthetic streams (conf3 machinery, conf4 arm set)")
    st = _synth3(seed=1)
    val = _synth3_val()
    inits = build_inits3(val, ARMS_BASE)
    out = run_all_arms4(st, inits, ARMS_BASE)
    A = out["arms"]
    check("T_PID beats plain ACI on excess debt",
          A["T_PID"]["excess_debt"] < 0.5 * A["F_a10"]["excess_debt"],
          f"{A['T_PID']['excess_debt']:.2f} vs {A['F_a10']['excess_debt']:.2f}")
    fi = out["frontier_eval"]["BP_sigma_PID"]
    check("informative scale + PID beats the frontier",
          fi["scorable"] and fi["ratio"] < 0.5,
          f"ratio {fi['ratio'] if fi['ratio'] is None else round(fi['ratio'], 3)}")
    stn = _synth3(seed=4, informative=False)
    outn = run_all_arms4(stn, build_inits3(_synth3_val(seed=780, informative=False),
                                           ARMS_BASE), ARMS_BASE)
    fn_ = outn["frontier_eval"]["B_sigma"]
    check("noise scale does not beat the frontier",
          (not fn_["scorable"]) or fn_["ratio"] > 0.5,
          f"ratio {fn_['ratio'] if fn_['ratio'] is None else round(fn_['ratio'], 3)}")
    st0 = _synth3(T=1500, shift_at=None, seed=2)
    out0 = run_all_arms4(st0, build_inits3(_synth3_val(seed=778), ARMS_BASE), ARMS_BASE)
    covs = {n: out0["arms"][n]["coverage"]
            for n in ("F_a10", "T_PID", "B_sigma", "BP_sigma_PID")}
    check("all controllers hold [0.88, 0.92] shift-free",
          all(0.88 <= v <= 0.92 for v in covs.values()),
          " ".join(f"{k} {v:.3f}" for k, v in covs.items()))

    print("\n3. matched packs: identical rng seeding -> identical hash")
    mk = lambda: [pack_record2((np.sort(np.random.RandomState(5).rand(80).astype(np.float32)),
                                np.random.RandomState(6).randint(0, 36, 80),
                                np.random.RandomState(7).randn(80).astype(np.float32)),
                               0.3, None, None, np.random.RandomState(9001 + i))
                  for i in range(4)]
    check("packs hash reproducible", packs_hash(mk()) == packs_hash(mk()))

    print("\n4. end-to-end smoke: both random-weight models through the full arm loop")
    for tag, model, soft, arms in (("levy", ml, False, ARMS_BASE),
                                   ("soft", ms, True, ARMS_SOFT)):
        vsteps, _ = forward_stream4(model, packs[:3], "cpu", 3, soft)
        ssteps, _ = forward_stream4(model, packs[3:], "cpu", 3, soft)
        from run_crps import fit_scale
        mu_v = np.concatenate([s.mu for s in vsteps])
        y_v = np.concatenate([s.y for s in vsteps])
        a0, b0 = fit_scale(np.concatenate([s.raw["sigma"] for s in vsteps]), mu_v, y_v)
        calib = {}
        if soft:
            r2 = np.random.RandomState(11)
            for k in ("ent", "part"):
                calib[k] = fit_signal_scale(
                    np.concatenate([s.raw[k] for s in vsteps]), mu_v, y_v, r2)
        attach_scales4(vsteps, (a0, b0), calib)
        attach_scales4(ssteps, (a0, b0), calib)
        inits = build_inits3(flatten3(vsteps), arms)
        # metrics2 requires the registered T/shift geometry: cycle the real
        # model-derived steps to T=1400 (smoke only; signals stay model-real)
        res = run_all_arms4((ssteps * 500)[:1400], inits, arms)
        bad = [n for n, m in res["arms"].items()
               if "skipped" not in m and not np.isfinite(m["excess_debt"])]
        check(f"{tag}: all arms finite", not bad, str(bad))
        json.loads(json.dumps(res["frontier_eval"]))  # JSON round-trip
        check(f"{tag}: frontier eval JSON round-trips", True)

    print("\n" + ("SELFTEST4 PASSED" if not fails else f"SELFTEST4 FAILED: {fails}"))
    return 0 if not fails else 1


# =====================================================================
# 8. CLI
# =====================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stream", choices=STREAMS4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=T_STEPS)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--soft-ckpt", default=None)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--pilot-dir", default=None)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest4(args)
    if args.train:
        train_soft(args); return 0
    if args.summarize:
        summarize(args); return 0
    if not args.stream:
        ap.error("need --stream / --train / --summarize / --selftest")
    run_stream4(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
