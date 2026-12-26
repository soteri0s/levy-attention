"""run_conf2_stream.py -- the runner of PROTOCOL_CONF2 (Levy-ACI, confirmation).

PROTOCOL_CONF killed the efficiency hypothesis: the sigma-hat-scaled score is not
narrower, it is 2.6-4.5% wider.  What survived, unregistered, was a transient
observation: under an abrupt coverage shift the scaled arms never left the
coverage band while plain ACI took up to 233 steps.  This file tests that
observation as a hypothesis, on record pools that did not produce it, against the
null that says the effect is width and nothing else.

The null is operationalised as a FRONTIER: fixed-score ACI is run at a grid of
more conservative targets alpha' in {0.10, 0.08, 0.06, 0.04, 0.02}, tracing
(mean width, excess coverage debt).  The arm under test has to sit strictly below
that frontier AT ITS OWN WIDTH.  "Just ask for more coverage with the cheap score"
is thus a competitor, not an unexamined alternative.

Primary metric (PROTOCOL_CONF2 section 5), against a common 0.90 operational floor:

    debt_t      = max(0, 0.90 - rolling_coverage_t)
    excess_debt = max(0, sum_post debt_t - T_post * mean_pre debt_t)

subtracting each arm's own steady-state debt rate so that an arm which merely sits
at higher coverage gets no credit for it.

MODES
    --stream {C0,C1,C2,C3,C4} --seed k   one stream/seed -> results_conf2_<stream>_seed<k>.json
    --score-gates                        score G1'..G5' -> GATES_CONF2.json
    --selftest                           synthetic check INCLUDING a calibration of the
                                         frontier test itself (no data, no torch)
    --check-assets

Pure-numpy machinery (Step, evidence_drift, rolling, recovery_time, conformal
quantile) and the torch-side packing/pass helpers are imported from
run_conf_stream.py, the verified runner of PROTOCOL_CONF; that file is not
modified, so its constant fingerprint stays valid.

Owners: S. Chatzis, L. Papadoulas.  Registered 2026-08-18 (PROTOCOL_CONF2).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_conf_stream import (  # noqa: E402  (verified PROTOCOL_CONF machinery)
    CFG, GAMMA0, KAPPA, RHO, D_MAX, WINDOW, N_MAX, M_MAX, PASS_BS,
    FRAC_BASE, FRAC_SHIFT, DROP_VAR_FRAC,
    Step, evidence_drift, rolling, recovery_time, conformal_quantile,
    zscore_pool, forward_stream, attach_scale, flatten,
    load_model, checkpoint_for, load_or_fit_head, _find_asset, _add_pilot_to_path,
)

# =====================================================================
# 1. PRE-REGISTERED CONSTANTS  (PROTOCOL_CONF2 sections 3-7; do not tune)
# =====================================================================
ALPHA = 0.10                  # the arm under test, and the common floor
FLOOR = 1.0 - ALPHA           # 0.90 operational coverage floor, same for every arm
ALPHA_GRID = (0.10, 0.08, 0.06, 0.04, 0.02)     # the fixed-score frontier
T_STEPS = 2000
SHIFT_AT = 1000
BURN_IN = 300                 # steps discarded from every metric
G1_FACTOR = 0.5               # B_sigma must beat the frontier by 2x
D_MIN_EFFECT = 1.0            # minimum detectable effect: the frontier must itself
                              # lose at least this much excess debt at B_sigma's width
                              # (1.0 = one coverage point sustained for 100 steps),
                              # else the seed is NOT SCORABLE -- there is no transient
                              # to fix and "0 <= 0.5*0" would pass vacuously
DO_NO_HARM_WIDTH = 1.01
DO_NO_HARM_COV = 0.01
TRUNC_TIME = 0.5              # C4: context keeps only observations with t <= this
SEEDS = (0, 1, 2, 3, 4)
STREAMS = ("C0", "C1", "C2", "C3", "C4")
USHCN_STREAMS = {"C3"}

_CONST_BLOB = json.dumps(dict(
    ALPHA=ALPHA, FLOOR=FLOOR, ALPHA_GRID=ALPHA_GRID, T_STEPS=T_STEPS,
    SHIFT_AT=SHIFT_AT, BURN_IN=BURN_IN, G1_FACTOR=G1_FACTOR,
    DO_NO_HARM_WIDTH=DO_NO_HARM_WIDTH, DO_NO_HARM_COV=DO_NO_HARM_COV,
    D_MIN_EFFECT=D_MIN_EFFECT,
    TRUNC_TIME=TRUNC_TIME, WINDOW=WINDOW, GAMMA0=GAMMA0, KAPPA=KAPPA, RHO=RHO,
    D_MAX=D_MAX, FRAC_BASE=FRAC_BASE, FRAC_SHIFT=FRAC_SHIFT,
    DROP_VAR_FRAC=DROP_VAR_FRAC, N_MAX=N_MAX, M_MAX=M_MAX, CFG=CFG,
), sort_keys=True)
FINGERPRINT = hashlib.sha256(_CONST_BLOB.encode()).hexdigest()[:12]


# =====================================================================
# 2. ARMS AND THE ONLINE LOOP  (per-arm alpha; pure numpy)
# =====================================================================
@dataclass
class Arm2:
    name: str
    scale: str                # 'none' | 'sigma' | 'head'
    alpha: float
    online: bool = True
    gate: bool = False
    frontier: bool = False    # part of the fixed-score frontier


ARMS = ([Arm2(f"F_a{int(a*100):02d}", "none", a, frontier=True) for a in ALPHA_GRID] +
        [Arm2("B_sigma", "sigma", ALPHA),
         Arm2("B_gate", "sigma", ALPHA, gate=True),
         Arm2("B_paid", "head", ALPHA),
         Arm2("B_static", "sigma", ALPHA, online=False)])
UNDER_TEST = "B_sigma"
FRONTIER_ARMS = [a.name for a in ARMS if a.frontier]


def _scale(st: Step, kind: str) -> np.ndarray:
    if kind == "none":
        return np.ones_like(st.mu)
    if kind == "sigma":
        return st.s_sigma
    return st.s_head


def run_arm2(arm: Arm2, steps: list[Step], D: np.ndarray, Q0: float) -> dict:
    T = len(steps)
    errs = np.zeros(T); widths = np.zeros(T)
    Q = Q0
    t0 = time.perf_counter()
    for t, st in enumerate(steps):
        s = _scale(st, arm.scale)
        half = Q * s
        errs[t] = float((np.abs(st.y - st.mu) > half).mean())
        widths[t] = float((2.0 * half).mean())
        if arm.online:
            g = GAMMA0 * (1.0 + KAPPA * D[t]) if arm.gate else GAMMA0
            Q = max(Q + g * (errs[t] - arm.alpha), 0.0)
    return dict(err=errs, width=widths, Q_final=Q,
                loop_seconds=time.perf_counter() - t0)


def metrics2(res: dict, shift_at: int = SHIFT_AT, burn: int = BURN_IN) -> dict:
    """PROTOCOL_CONF2 section 5.  Everything is measured after the burn-in."""
    err, width = res["err"], res["width"]
    T = len(err)
    cov = 1.0 - rolling(err, WINDOW)
    debt = np.maximum(0.0, FLOOR - cov)          # NaN before the window fills
    pre = slice(burn, shift_at)
    post = slice(shift_at, T)
    n_post = T - shift_at
    if n_post < WINDOW:
        raise SystemExit(f"only {n_post} post-shift steps for a {WINDOW}-step window; "
                         f"the registered config has {T_STEPS-SHIFT_AT}")
    if shift_at - burn < WINDOW:
        raise SystemExit(f"burn-in {burn} leaves only {shift_at-burn} pre-shift steps "
                         f"for a {WINDOW}-step window; the registered config has "
                         f"{SHIFT_AT-BURN_IN}")
    rate_pre = float(np.nanmean(debt[pre]))
    debt_post = float(np.nansum(debt[post]))
    excess = max(0.0, debt_post - n_post * rate_pre)
    cov_pre = float(np.nanmean(cov[pre]))
    cov_post_min = float(np.nanmin(cov[post]))
    return {
        "excess_debt": excess,
        "debt_post": debt_post,
        "debt_rate_pre": rate_pre,
        "worst_drop": cov_pre - cov_post_min,
        "cov_pre": cov_pre,
        "cov_post": float(1.0 - err[post].mean()),
        "cov_post_min": cov_post_min,
        "coverage": float(1.0 - err[burn:].mean()),
        "width_mean": float(width[burn:].mean()),
        "width_pre": float(width[pre].mean()),
        "width_post": float(width[post].mean()),
        "recovery_steps": recovery_time(err, shift_at),
        "recovery_steps_censored": (n_post if recovery_time(err, shift_at) is None
                                    else int(recovery_time(err, shift_at))),
        "Q_final": float(res["Q_final"]),
        "loop_seconds": float(res["loop_seconds"]),
    }


def frontier_at(points: list[tuple[float, float]], w: float):
    """Linear interpolation of excess_debt against width; None outside the hull
    (PROTOCOL_CONF2 section 6 forbids extrapolation)."""
    pts = sorted(points)
    ws = np.array([p[0] for p in pts]); ds = np.array([p[1] for p in pts])
    if not (ws[0] <= w <= ws[-1]):
        return None
    return float(np.interp(w, ws, ds))


def run_all_arms2(steps: list[Step], inits: dict) -> dict:
    D = evidence_drift(steps)
    T = len(D)
    gam = GAMMA0 * (1.0 + KAPPA * D)
    out = {"gate": {"D_mean": float(D.mean()), "fired_frac": float((D > 0).mean()),
                    "fired_frac_ge_one": float((D >= 1.0).mean()),
                    "weight_deviation": float(np.abs(gam / gam.sum() - 1.0 / T).sum()),
                    "trace_every_10": [float(v) for v in D[::10]]},
           "arms": {}, "traces": {}}
    for arm in ARMS:
        if arm.scale == "head" and steps[0].s_head is None:
            out["arms"][arm.name] = {"skipped": "no post-hoc head"}
            continue
        r = run_arm2(arm, steps, D, inits[arm.name])
        out["arms"][arm.name] = metrics2(r)
        out["traces"][arm.name] = {
            "coverage_roll_every_10": [None if np.isnan(v) else float(v)
                                       for v in (1.0 - rolling(r["err"], WINDOW))[::10]]}
    # the frontier, evaluated here so the raw file carries it
    pts = [(out["arms"][n]["width_mean"], out["arms"][n]["excess_debt"])
           for n in FRONTIER_ARMS]
    b = out["arms"][UNDER_TEST]
    def _against(arm_name):
        o = out["arms"][arm_name]
        f = frontier_at(pts, o["width_mean"])
        if f is None:
            why = "width outside the frontier hull"
        elif f < D_MIN_EFFECT:
            why = f"frontier excess debt {f:.3f} < D_MIN_EFFECT {D_MIN_EFFECT}"
        else:
            why = None
        return {"width": o["width_mean"], "debt_frontier": f, "debt": o["excess_debt"],
                "ratio": None if (f is None or f <= 0) else o["excess_debt"] / f,
                "scorable": why is None, "not_scorable_reason": why,
                "beats_frontier": (None if why else
                                   bool(o["excess_debt"] <= G1_FACTOR * f))}

    main = _against(UNDER_TEST)
    out["frontier"] = {
        "points": [{"arm": n, "width": out["arms"][n]["width_mean"],
                    "excess_debt": out["arms"][n]["excess_debt"]} for n in FRONTIER_ARMS],
        "width_under_test": main["width"], "debt_frontier": main["debt_frontier"],
        "debt_under_test": main["debt"], "ratio": main["ratio"],
        "scorable": main["scorable"], "not_scorable_reason": main["not_scorable_reason"],
        "beats_frontier": main["beats_frontier"],
        "monotone": bool(np.all(np.diff([p[1] for p in sorted(pts)]) <= 1e-9)),
    }
    for other in ("B_gate", "B_paid"):
        if "skipped" not in out["arms"].get(other, {}):
            out["frontier"][other] = _against(other)
    return out


def build_inits2(val: dict) -> dict:
    """Each arm warm-starts at its OWN split-conformal validation quantile at its
    OWN alpha, so the frontier gets no initialisation handicap."""
    abs_r = np.abs(val["y"] - val["mu"])
    inits, q = {}, {}
    for arm in ARMS:
        if arm.scale == "none":
            s = np.ones_like(abs_r)
        elif arm.scale == "sigma":
            s = val["s_sigma"]
        else:
            s = val["s_head"] if val.get("s_head") is not None else np.ones_like(abs_r)
        inits[arm.name] = conformal_quantile(abs_r / s, arm.alpha)
        q[arm.name] = inits[arm.name]
    inits["_q"] = q
    return inits


# =====================================================================
# 3. STREAM CONSTRUCTION  (PROTOCOL_CONF2 section 3)
# =====================================================================
def pack_record2(rec, frac, drop_vars, trunc_time, rng,
                 m_max=M_MAX, n_max=N_MAX):
    """As PROTOCOL_CONF's pack_record, plus C4's context truncation.  Targets are
    always drawn from ALL observations first; the shift acts on the CONTEXT only."""
    import torch
    t, v, x = rec
    s = len(t)
    n_tgt = max(1, min(int(round(frac * s)), m_max))
    tgt = np.zeros(s, bool)
    tgt[rng.choice(s, n_tgt, replace=False)] = True
    ot, ov, ox = t[~tgt], v[~tgt], x[~tgt]
    if drop_vars is not None and len(drop_vars):
        keep = ~np.isin(ov, drop_vars)
        ot, ov, ox = ot[keep], ov[keep], ox[keep]
    if trunc_time is not None:
        keep = ot <= trunc_time
        if keep.sum() < 1:                     # never hand the model an empty context
            keep = np.argsort(ot)[:1]
            ot, ov, ox = ot[keep], ov[keep], ox[keep]
        else:
            ot, ov, ox = ot[keep], ov[keep], ox[keep]
    qt, qv, qx = t[tgt], v[tgt], x[tgt]

    def pad(a, size, dt):
        out = np.zeros(size, dt); out[:min(len(a), size)] = a[:size]; return out

    b = {"obs_time": pad(ot, n_max, np.float32), "obs_var": pad(ov, n_max, np.int64),
         "obs_val": pad(ox, n_max, np.float32),
         "obs_mask": pad(np.ones(len(ot)), n_max, np.float32).astype(bool),
         "q_time": pad(qt, m_max, np.float32), "q_var": pad(qv, m_max, np.int64),
         "q_val": pad(qx, m_max, np.float32),
         "q_mask": pad(np.ones(len(qt)), m_max, np.float32).astype(bool)}
    return {k: torch.from_numpy(val) for k, val in b.items()}


def stream_plan2(stream: str, pool: list, T: int, seed: int, n_vars: int):
    rng = np.random.RandomState(2000 + seed)
    drop = None
    if stream == "C2":
        drop = np.sort(rng.choice(n_vars, int(round(DROP_VAR_FRAC * n_vars)),
                                  replace=False))
    idx = []
    while len(idx) < T:
        idx.extend(rng.permutation(len(pool)).tolist())
    recs = [pool[i] for i in idx[:T]]
    meta = {"pool": len(pool), "passes": T / len(pool)}
    fracs = [FRAC_BASE] * T
    drops = [None] * T
    truncs = [None] * T
    if stream in ("C1", "C3"):
        fracs = [FRAC_BASE] * SHIFT_AT + [FRAC_SHIFT] * (T - SHIFT_AT)
    elif stream == "C2":
        drops = [None] * SHIFT_AT + [drop] * (T - SHIFT_AT)
        meta["dropped_vars"] = drop.tolist()
    elif stream == "C4":
        truncs = [None] * SHIFT_AT + [TRUNC_TIME] * (T - SHIFT_AT)
    elif stream != "C0":
        raise SystemExit(f"unknown stream {stream}")
    return list(zip(recs, fracs, drops, truncs)), meta


# =====================================================================
# 4. ONE STREAM x ONE SEED
# =====================================================================
def run_stream2(args) -> dict:
    import torch
    from torch.utils.data import DataLoader

    pilot = _add_pilot_to_path(args.pilot_dir)
    print(f"pilot_e2: {pilot}", flush=True)
    from data_physionet import load_all, InterpolationDataset, VARS
    from run_crps import predict_all, fit_scale

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ushcn = args.stream in USHCN_STREAMS

    if ushcn:
        from data_ushcn_interp import load_ushcn, N_VARS_USHCN
        splits, mean, std = load_ushcn(seed=args.seed)
        n_vars = N_VARS_USHCN
        ckpt = args.ckpt or _find_asset(f"ushcn_base_seed{args.seed}.pt", args.assets)
        if ckpt is None:
            raise SystemExit("C3 needs ushcn_base_seed{k}.pt (see DEVIATION-1); "
                             "run train_ushcn_base.py first")
        pool = zscore_pool(splits["test"], mean, std)
        tag = "ushcn"
    else:
        splits, mean, std = load_all(seed=0)      # split seed 0: the checkpoints' split
        n_vars = len(VARS)
        ckpt = args.ckpt or checkpoint_for(args.seed, args.assets)
        from run_cohort import load_setb
        pool = load_setb(mean, std)               # already z-scored; set-a test retired
        tag = "physio"
    print(f"checkpoint: {ckpt}  device: {device}  pool: {len(pool)} records", flush=True)

    model = load_model(ckpt, n_vars, device)

    # ---- frozen calibration, companion procedure -----------------------
    calib_file = f"conf2_calib_{tag}_seed{args.seed}.json"
    va_ds = InterpolationDataset(splits["val"], mean, std, target_frac=FRAC_BASE,
                                 seed=args.seed, resample_each_epoch=False)
    va_dl = DataLoader(va_ds, batch_size=64)
    ref_mae = None
    if os.path.exists(calib_file) and not args.refit_calib:
        c = json.load(open(calib_file)); a, b = c["scale_fit"]; ref_mae = c.get("val_mae")
        print(f"calibration (cached): a={a:.4f} b={b:.4f}", flush=True)
    else:
        mu_v, y_v, sig_v = predict_all(model, va_dl, device)
        a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
        ref_mae = float(np.abs(mu_v - y_v).mean())
        json.dump({"scale_fit": [a, b], "ckpt": ckpt, "val_mae": ref_mae},
                  open(calib_file, "w"))
        print(f"calibration (fresh):  a={a:.4f} b={b:.4f}  val MAE {ref_mae:.4f}", flush=True)

    head, head_info = (None, {"source": None})
    if not args.no_a6:
        tr_ds = InterpolationDataset(splits["train"], mean, std, target_frac=FRAC_BASE,
                                     seed=args.seed, resample_each_epoch=True)
        head, head_info = load_or_fit_head(model, tr_ds, device, args.seed, args.assets,
                                           fit=not args.no_fit_posthoc,
                                           prefix="ushcn_" if ushcn else "")

    # ---- validation arrays, warm starts, and the packing guard ----------
    val_pool = zscore_pool(splits["val"], mean, std)
    val_packs = [pack_record2(r, FRAC_BASE, None, None,
                              np.random.RandomState(9000 + args.seed + i))
                 for i, r in enumerate(val_pool)]
    val_steps, _ = forward_stream(model, val_packs, device, head, args.bs)
    attach_scale(val_steps, a, b)
    val = flatten(val_steps)
    own_mae = float(np.abs(val["y"] - val["mu"]).mean())
    ratio = own_mae / max(ref_mae, 1e-12)
    print(f"val MAE: stream path {own_mae:.4f} vs InterpolationDataset {ref_mae:.4f} "
          f"({ratio:.3f}x)", flush=True)
    if not 0.75 <= ratio <= 1.30:
        raise SystemExit(f"ABORT: packing disagrees with the calibrated path "
                         f"({ratio:.2f}x). Refusing to produce numbers.")
    inits = build_inits2(val)
    print("warm starts: " + "  ".join(f"{k}={v:.3f}" for k, v in inits["_q"].items()),
          flush=True)

    # ---- the stream -----------------------------------------------------
    # stream_seed defaults to the checkpoint seed (the registered runs).  A
    # different value re-rolls ONLY the stream randomness (record order, target
    # masks, and for C2 the dropped-variable subset) on the same frozen
    # checkpoint -- the post-hoc estimation mode of DEVIATION-2.  Such runs are
    # written under another filename and flagged, and the gate scorer ignores them.
    ss = args.seed if args.stream_seed is None else args.stream_seed
    estimation = ss != args.seed
    if estimation:
        print(f"POST-HOC ESTIMATION RUN (DEVIATION-2): checkpoint seed {args.seed}, "
              f"stream seed {ss} -- excluded from gate scoring", flush=True)
    plan, meta = stream_plan2(args.stream, pool, args.T, ss, n_vars)
    rng = np.random.RandomState(60000 + 97 * ss)
    packs = [pack_record2(rec, f, d, tr, rng) for rec, f, d, tr in plan]
    steps, pass_secs = forward_stream(model, packs, device, head, args.bs)
    attach_scale(steps, a, b)
    print(f"{len(steps)} record-steps, {sum(len(s.y) for s in steps)} queries, "
          f"{pass_secs:.1f}s of passes", flush=True)
    if args.T != T_STEPS:
        print(f"WARNING: T={args.T} is not the registered {T_STEPS}; the shift point "
              f"({SHIFT_AT}) and burn-in ({BURN_IN}) are fixed constants and do not "
              f"scale with it.", flush=True)
    if len(steps) < SHIFT_AT + WINDOW + 1:
        raise SystemExit(f"T={len(steps)} leaves no measurable post-shift segment "
                         f"(shift at {SHIFT_AT}, window {WINDOW}).")

    res = run_all_arms2(steps, inits)
    out = {"protocol": "PROTOCOL_CONF2", "fingerprint": FINGERPRINT,
           "posthoc_estimation": estimation, "stream_seed": ss,
           "stream": args.stream, "seed": args.seed, "T": len(steps),
           "shift_at": SHIFT_AT, "burn_in": BURN_IN, "dataset": tag,
           "device": device, "checkpoint": ckpt, "scale_fit": [a, b],
           "posthoc_head": head_info, "stream_meta": meta,
           "pass_seconds": pass_secs, "val_mae_ratio": ratio,
           "warm_starts": inits["_q"], "constants": json.loads(_CONST_BLOB), **res}
    fn = (f"results_conf2x_{args.stream}_seed{args.seed}_ss{ss}.json" if estimation
          else f"results_conf2_{args.stream}_seed{args.seed}.json")
    json.dump(out, open(fn, "w"), indent=2)
    print_table2(out)
    print(f"CONF2_{args.stream}_SEED{args.seed}_DONE -> {fn}", flush=True)
    return out


def print_table2(out: dict) -> None:
    print(f"\n--- {out['stream']} seed {out['seed']} ({out['dataset']}) ---")
    hdr = (f"{'arm':12s} {'alpha':>6s} {'cov':>7s} {'width':>8s} {'exc_debt':>9s} "
           f"{'worst_drop':>10s} {'recov':>6s}")
    print(hdr); print("-" * len(hdr))
    for arm in ARMS:
        m = out["arms"].get(arm.name, {})
        if "skipped" in m:
            print(f"{arm.name:12s}   skipped"); continue
        r = m.get("recovery_steps")
        print(f"{arm.name:12s} {arm.alpha:6.2f} {m['coverage']:7.4f} {m['width_mean']:8.4f} "
              f"{m['excess_debt']:9.3f} {m['worst_drop']:10.4f} "
              f"{('--' if r is None else r):>6}")
    f = out["frontier"]
    fr = "n/a" if f["debt_frontier"] is None else f"{f['debt_frontier']:.3f}"
    rt = "n/a" if f["ratio"] is None else f"{f['ratio']:.3f}"
    print(f"\nFRONTIER at width {f['width_under_test']:.4f}: debt {fr} | "
          f"B_sigma debt {f['debt_under_test']:.3f} | ratio {rt}  "
          f"(G1' needs <= {G1_FACTOR})")
    if not f["scorable"]:
        print(f"  NOT SCORABLE: {f['not_scorable_reason']}")
    print()


# =====================================================================
# 5. GATE SCORING  (PROTOCOL_CONF2 section 7)
# =====================================================================
def _load2():
    R, fps = {}, set()
    for fn in sorted(glob.glob("results_conf2_*_seed*.json")):
        d = json.load(open(fn)); fps.add(d.get("fingerprint"))
        R.setdefault(d["stream"], {})[d["seed"]] = d
    if len(fps) > 1:
        raise SystemExit(f"mixed fingerprints {fps} -- refusing")
    return R


def _frontier_gate(R, stream, arm=UNDER_TEST):
    det, n_ok = {}, 0
    for seed in sorted(R.get(stream, {})):
        d = R[stream][seed]
        f = d["frontier"] if arm == UNDER_TEST else d["frontier"].get(arm, {})
        db = f.get("debt_under_test" if arm == UNDER_TEST else "debt")
        fr = f.get("debt_frontier")
        if not f.get("scorable"):
            det[seed] = {"scorable": False, "ok": False,
                         "why": f.get("not_scorable_reason"), "debt": db,
                         "debt_frontier": fr}
            continue
        ok = db <= G1_FACTOR * fr
        n_ok += ok
        det[seed] = {"scorable": True, "debt": db, "debt_frontier": fr,
                     "ratio": db / fr, "ok": bool(ok)}
    return {"n_ok": n_ok, "pass": n_ok >= 4, "per_seed": det}


def score_gates2(_args=None) -> dict:
    R = _load2()
    if not R:
        raise SystemExit("no results_conf2_*.json here")
    G = {"protocol": "PROTOCOL_CONF2", "fingerprint": FINGERPRINT,
         "streams_found": {s: sorted(R[s]) for s in R}, "gates": {}, "notes": []}

    g1 = {"rule": f"C1 and C2: excess_debt(B_sigma) <= {G1_FACTOR} x frontier(width), "
                  f">=4/5 seeds each", "per_stream": {}}
    oks = []
    for st in ("C1", "C2"):
        if st not in R:
            G["notes"].append(f"G1' not scorable on {st}: missing"); oks.append(False); continue
        g1["per_stream"][st] = _frontier_gate(R, st); oks.append(g1["per_stream"][st]["pass"])
    g1["pass"] = bool(oks) and all(oks) and len(oks) == 2
    G["gates"]["G1p_transient_matched_width"] = g1

    g2 = {"rule": "C3 (USHCN): same frontier test, >=4/5 seeds"}
    g2.update(_frontier_gate(R, "C3") if "C3" in R else {"pass": False, "n_ok": 0})
    if "C3" not in R:
        G["notes"].append("G2' not scorable: C3 missing")
    G["gates"]["G2p_second_dataset"] = g2

    g3 = {"rule": f"C0: width(B_sigma) <= {DO_NO_HARM_WIDTH} x width(F_a10) and "
                  f"|cov diff| <= {DO_NO_HARM_COV}, >=4/5 seeds", "per_seed": {}}
    n = 0
    if "C0" in R:
        for seed in sorted(R["C0"]):
            A = R["C0"][seed]["arms"]
            wb, wf = A["B_sigma"]["width_mean"], A["F_a10"]["width_mean"]
            cb, cf = A["B_sigma"]["coverage"], A["F_a10"]["coverage"]
            ok = (wb <= DO_NO_HARM_WIDTH * wf) and (abs(cb - cf) <= DO_NO_HARM_COV)
            n += ok
            g3["per_seed"][seed] = {"width_ratio": wb / wf, "cov_gap": cb - cf,
                                    "ok": bool(ok)}
    else:
        G["notes"].append("G3' not scorable: C0 missing -- MANDATORY")
    g3["n_ok"] = n; g3["pass"] = n >= 4
    G["gates"]["G3p_do_no_harm"] = g3

    g4 = {"rule": "C4 (context truncation): same frontier test, >=4/5 seeds"}
    g4.update(_frontier_gate(R, "C4") if "C4" in R else {"pass": False, "n_ok": 0})
    if "C4" not in R:
        G["notes"].append("G4' not scorable: C4 missing")
    G["gates"]["G4p_new_shift_mode"] = g4

    g5 = {"rule": "B_paid against the same frontier; report only", "per_stream": {}}
    for st in sorted(R):
        g5["per_stream"][st] = _frontier_gate(R, st, arm="B_paid")["per_seed"]
    G["gates"]["G5p_free_vs_paid"] = g5

    mandatory = g1["pass"] and g3["pass"]
    if not mandatory:
        v, act = "KILL", ("G1' and/or G3' failed. Kill the whole Levy-ACI line: "
                          "PROTOCOL_CONF's negative stands alone, the chapter closes "
                          "next to BEV and REC, and no further protocol is written.")
    elif g2["pass"]:
        v, act = "FULL PAPER", ("G1' and G3' and G2' hold. Two-dataset claim: "
                               "transient-freedom at matched width, with the "
                               "efficiency negative stated in the abstract.")
    else:
        v, act = "SHORT PAPER", ("G1' and G3' hold, G2' does not. Single-dataset "
                                 "claim, workshop scale, G2' reported as a measured "
                                 "negative.")
    G["verdict"], G["action"] = v, act
    json.dump(G, open("GATES_CONF2.json", "w"), indent=2)

    print("\n=============== PROTOCOL_CONF2 GATES ===============")
    for k, g in G["gates"].items():
        if k.startswith("G5"):
            print(f"{k:32s}  (report only)"); continue
        extra = f"  ({g.get('n_ok')}/5)" if "n_ok" in g else ""
        if k.startswith("G1"):
            extra = "  " + " ".join(f"{s}:{v['n_ok']}/5" for s, v in g["per_stream"].items())
        print(f"{k:32s}  {'PASS' if g.get('pass') else 'fail'}{extra}")
    for nte in G["notes"]:
        print(f"  ! {nte}")
    print("----------------------------------------------------")
    print(f"VERDICT: {v}\nACTION : {act}")
    print("====================================================\nGATES2_DONE")
    return G


# =====================================================================
# 6. SELFTEST -- including a calibration of the frontier test itself
# =====================================================================
def _synth2(T=T_STEPS, shift_at=SHIFT_AT, seed=0, mode="oracle",
            err_gain=2.0, track=1.0, lam_gain=0.4):
    """mode='oracle'  : s tracks the per-query truth and the shift (track=1)
       mode='partial' : s tracks the truth but only `track` of the shift
       mode='noise'   : s is independent of the error (pure noise scale)
    The shift multiplies the true error scale by err_gain and divides the
    evidence by 1/lam_gain."""
    rng = np.random.RandomState(seed)
    steps = []
    for t in range(T):
        m = rng.randint(25, 55)
        base = np.exp(rng.normal(0.0, 0.6, m))
        shifted = t >= shift_at
        sig_true = base * (err_gain if shifted else 1.0)
        lam = np.exp(rng.normal(np.log(600.0), 0.3, m)) * (lam_gain if shifted else 1.0)
        y = rng.normal(0.0, sig_true)
        if mode == "noise":
            s = np.exp(rng.normal(0.0, 0.6, m))
        else:
            g = (1.0 + track * (err_gain - 1.0)) if shifted else 1.0
            s = base * g * np.exp(rng.normal(0.0, 0.20, m))
        st = Step(mu=np.zeros(m), y=y, sigma=s, lam=lam)
        st.s_sigma = s
        st.s_head = s * np.exp(rng.normal(0.0, 0.4, m))
        steps.append(st)
    return steps


def _synth2_val(seed=777, n=30000, mode="oracle"):
    rng = np.random.RandomState(seed)
    base = np.exp(rng.normal(0.0, 0.6, n))
    y = rng.normal(0.0, base)
    s = (np.exp(rng.normal(0.0, 0.6, n)) if mode == "noise"
         else base * np.exp(rng.normal(0.0, 0.20, n)))
    return {"mu": np.zeros(n), "y": y, "s_sigma": s,
            "s_head": s * np.exp(rng.normal(0.0, 0.4, n))}


def selftest2(_a=None) -> int:
    fails = []

    def check(name, cond, detail=""):
        print(f"  [{'ok ' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
        if not cond:
            fails.append(name)

    def show(out, label):
        print(f"  {label}")
        for arm in ARMS:
            m = out["arms"][arm.name]
            print(f"    {arm.name:12s} a={arm.alpha:.2f} cov {m['coverage']:.4f} "
                  f"w {m['width_mean']:7.3f} excess_debt {m['excess_debt']:8.3f}")
        f = out["frontier"]
        print(f"    frontier@{f['width_under_test']:.3f} = "
              f"{f['debt_frontier'] if f['debt_frontier'] is None else round(f['debt_frontier'],3)}"
              f"   B_sigma = {f['debt_under_test']:.3f}   "
              f"ratio = {None if f['ratio'] is None else round(f['ratio'],3)}"
              f"   monotone={f['monotone']}")
        return f

    print("PROTOCOL_CONF2 selftest (synthetic, no data, no torch)")
    print(f"constants fingerprint {FINGERPRINT}\n")

    print("1. CALIBRATION OF THE TEST -- a pure-noise scale must NOT beat the frontier")
    out_n = run_all_arms2(_synth2(seed=1, mode="noise"), build_inits2(_synth2_val(mode="noise")))
    fn = show(out_n, "noise scale:")
    check("noise-scale seed is scorable (width inside the hull)", fn["scorable"])
    check("noise scale does NOT beat the frontier by 2x",
          fn["ratio"] is None or fn["ratio"] > G1_FACTOR,
          f"ratio {None if fn['ratio'] is None else round(fn['ratio'],3)} "
          f"(must exceed {G1_FACTOR}; if it did not, the test would pass on noise)")

    print("\n2. an oracle scale, which anticipates the shift, MUST beat the frontier")
    out_o = run_all_arms2(_synth2(seed=2, mode="oracle"), build_inits2(_synth2_val()))
    fo = show(out_o, "oracle scale:")
    check("oracle-scale seed is scorable", fo["scorable"])
    check("oracle scale beats the frontier by >=2x",
          fo["scorable"] and fo["ratio"] <= G1_FACTOR,
          f"ratio {None if fo['ratio'] is None else round(fo['ratio'],3)}")
    check("the test discriminates oracle from noise",
          fo["scorable"] and fn["scorable"] and fo["ratio"] < fn["ratio"],
          f"{fo['ratio']:.3f} vs {fn['ratio']:.3f}")

    print("\n3. a partially-tracking scale sits between the two")
    out_p = run_all_arms2(_synth2(seed=3, mode="partial", track=0.45),
                          build_inits2(_synth2_val()))
    fp = out_p["frontier"]
    print(f"    partial(0.45) ratio = "
          f"{None if fp['ratio'] is None else round(fp['ratio'],3)}")
    check("partial tracking is worse than oracle",
          fp["scorable"] and fo["scorable"] and fp["ratio"] >= fo["ratio"])

    print("\n4. the frontier itself behaves")
    pts = [(out_o["arms"][n]["width_mean"], out_o["arms"][n]["excess_debt"])
           for n in FRONTIER_ARMS]
    ws = [p[0] for p in sorted(pts)]
    check("width increases as alpha' decreases", all(np.diff(ws) > 0), f"{[round(w,2) for w in ws]}")
    check("excess debt decreases as width increases", out_o["frontier"]["monotone"],
          f"{[round(p[1],1) for p in sorted(pts)]}")
    check("no extrapolation outside the hull",
          frontier_at(pts, ws[-1] * 2.0) is None and frontier_at(pts, ws[0] * 0.5) is None)
    check("interpolation at a frontier point returns that point's debt",
          abs(frontier_at(pts, ws[1]) - sorted(pts)[1][1]) < 1e-9)

    print("\n5. no-shift stream: nobody accrues excess debt")
    out0 = run_all_arms2(_synth2(T=1500, shift_at=10**9, seed=4, mode="oracle"),
                         build_inits2(_synth2_val()))
    ed = [out0["arms"][a.name]["excess_debt"] for a in ARMS]
    print(f"    excess debts: {[round(e,3) for e in ed]}")
    check("excess debt is ~0 for every arm without a shift", max(ed) < 1.0, f"max {max(ed):.3f}")
    check("a stream with no transient is NOT scorable on the frontier",
          not out0["frontier"]["scorable"],
          f"reason: {out0['frontier']['not_scorable_reason']}")
    check("do-no-harm: B_sigma width within 1% of F_a10 when the scale is good",
          out0["arms"]["B_sigma"]["width_mean"] <=
          DO_NO_HARM_WIDTH * out0["arms"]["F_a10"]["width_mean"],
          f"{out0['arms']['B_sigma']['width_mean']/out0['arms']['F_a10']['width_mean']:.4f}x")

    print("\n6. mechanics")
    r = run_arm2(ARMS[0], _synth2(T=900, shift_at=600, seed=5), np.zeros(900), 1.0)
    m = metrics2(r, shift_at=600, burn=BURN_IN)
    check("excess_debt is never negative", m["excess_debt"] >= 0.0)
    check("burn-in is respected (pre window starts after it)", BURN_IN > WINDOW)
    check("every arm targets its registered alpha",
          [a.alpha for a in ARMS if a.frontier] == list(ALPHA_GRID))
    check("the arm under test targets the floor",
          next(a for a in ARMS if a.name == UNDER_TEST).alpha == ALPHA)

    print("\n" + ("SELFTEST2 PASSED" if not fails else f"SELFTEST2 FAILED: {fails}"))
    return 0 if not fails else 1


# =====================================================================
# 7. CLI
# =====================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stream", choices=STREAMS)
    ap.add_argument("--seed", type=int, default=0,
                    help="checkpoint seed (ens_s{k} / ushcn_base_seed{k})")
    ap.add_argument("--stream-seed", type=int, default=None,
                    help="re-roll ONLY the stream RNG on the same checkpoint "
                         "(post-hoc estimation, DEVIATION-2; excluded from gates)")
    ap.add_argument("--T", type=int, default=T_STEPS)
    ap.add_argument("--bs", type=int, default=PASS_BS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--pilot-dir", default=None)
    ap.add_argument("--refit-calib", action="store_true")
    ap.add_argument("--no-a6", action="store_true")
    ap.add_argument("--no-fit-posthoc", action="store_true")
    ap.add_argument("--score-gates", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-assets", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest2(args)
    if args.check_assets:
        _add_pilot_to_path(args.pilot_dir)
        for s in SEEDS:
            print(f"physio seed {s}: {_find_asset(f'ens_s{s}.pt', args.assets) or 'MISSING'}")
            print(f"ushcn  seed {s}: {_find_asset(f'ushcn_base_seed{s}.pt', args.assets) or 'MISSING'}")
        print(f"ushcn data      : {'present' if os.path.exists('data/ushcn/processed/ushcn.pt') else 'MISSING'}")
        print(f"fingerprint     : {FINGERPRINT}")
        return 0
    if args.score_gates:
        score_gates2(args); return 0
    if not args.stream:
        ap.error("need --stream / --score-gates / --selftest / --check-assets")
    run_stream2(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
