"""run_conf3_hardening.py -- the HARDENING study (declared plan in HARDENING.md).

Descriptive, no gates. Four questions:
  Q1  does B_sigma's matched-width transient advantage survive conformal PI/PID
      control and DtACI expert aggregation?
  Q2  do cheap input-side scales (time gap, local density) or sampling scales
      (K-draw, MC-dropout) reproduce it?
  Q3  which factor of sigma-hat carries it: trSigma_V, 1/Lambda, or the product?
  Q4  is scale-side + threshold-side adaptation additive?

Streams C0/C1/C2/C4 of PROTOCOL_CONF2 unchanged; same frozen checkpoints; the
per-record forward grows from 1 pass to 29 (mean + 8 Poisson + 20 dropout).

MODES
    --stream {C0,C1,C2,C4} --seed k    -> results_conf3_<stream>_seed<k>.json
    --summarize                        -> HARDENING_SUMMARY.json + tables
    --selftest                         validates the PID/DtACI implementations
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
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_conf_stream import (  # noqa: E402
    GAMMA0, WINDOW, FRAC_BASE,
    Step, rolling, conformal_quantile, zscore_pool,
    load_model, checkpoint_for, load_or_fit_head, _find_asset, _add_pilot_to_path,
)
from run_conf2_stream import (  # noqa: E402
    ALPHA, FLOOR, ALPHA_GRID, T_STEPS, SHIFT_AT, BURN_IN, D_MIN_EFFECT,
    stream_plan2, pack_record2, metrics2, frontier_at,
)

# =====================================================================
# 1. DECLARED CONSTANTS  (HARDENING.md section 2; fixed before any run)
# =====================================================================
K_DRAW = 8                    # Poisson redraw passes (free sampling scale)
MC_PASSES = 20                # train-mode dropout passes (paid sampling scale)
EPS_WIN = 1.0 / 16.0          # density window for the Z_dens heuristic
VAL_FIT_N = 20000             # fixed validation subsample for CRPS affine fits
# PI / PID controller
KI_FRAC = 0.5                 # K_I = KI_FRAC * q_init
C_SAT = 30.0
SC_WINDOW = 100               # scorecaster rolling window (per-record step scores)
SC_MIN = 10                   # steps before the scorecaster engages
# DtACI
DT_GAMMAS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
DT_ETA = 2.0
STREAMS3 = ("C0", "C1", "C2", "C4")

_CONST3 = json.dumps(dict(K_DRAW=K_DRAW, MC_PASSES=MC_PASSES, EPS_WIN=EPS_WIN,
                          VAL_FIT_N=VAL_FIT_N, KI_FRAC=KI_FRAC, C_SAT=C_SAT,
                          SC_WINDOW=SC_WINDOW, SC_MIN=SC_MIN, DT_GAMMAS=DT_GAMMAS,
                          DT_ETA=DT_ETA, GAMMA0=GAMMA0, ALPHA=ALPHA,
                          ALPHA_GRID=ALPHA_GRID, T_STEPS=T_STEPS,
                          SHIFT_AT=SHIFT_AT, BURN_IN=BURN_IN), sort_keys=True)
FINGERPRINT3 = hashlib.sha256(_CONST3.encode()).hexdigest()[:12]

SCALE_KEYS = ("sigma", "trS", "invlam", "dtsame", "dens", "kdraw", "mcdrop", "head")


@dataclass
class Arm3:
    name: str
    scale: str                # 'none' or one of SCALE_KEYS
    ctrl: str                 # 'static' | 'aci' | 'pi' | 'pid' | 'dtaci'
    alpha: float = ALPHA
    frontier: bool = False


ARMS3 = ([Arm3(f"F_a{int(a*100):02d}", "none", "aci", a, frontier=True)
          for a in ALPHA_GRID] +
         [Arm3("T_PI", "none", "pi"),
          Arm3("T_PID", "none", "pid"),
          Arm3("T_DtACI", "none", "dtaci"),
          Arm3("B_sigma", "sigma", "aci"),
          Arm3("Z_trS", "trS", "aci"),
          Arm3("Z_invlam", "invlam", "aci"),
          Arm3("Z_dtsame", "dtsame", "aci"),
          Arm3("Z_dens", "dens", "aci"),
          Arm3("Z_kdraw", "kdraw", "aci"),
          Arm3("Z_mcdrop", "mcdrop", "aci"),
          Arm3("B_paid", "head", "aci"),
          Arm3("B_static", "sigma", "static"),
          Arm3("BP_sigma_PI", "sigma", "pi"),
          Arm3("BP_sigma_PID", "sigma", "pid")])
FRONTIER3 = [a.name for a in ARMS3 if a.frontier]
UNDER_TEST3 = "B_sigma"


# =====================================================================
# 2. CONTROLLERS  (HARDENING.md section 2; pure numpy)
# =====================================================================
def _sat(C, t, K_I):
    """Saturated integrator r_t (Angelopoulos et al. 2023, tan form)."""
    x = C * math.log(t + 2.0) / (C_SAT * (t + 1.0))
    return K_I * math.tan(max(-1.45, min(1.45, x)))


def run_arm3(arm: Arm3, steps, init: float) -> dict:
    T = len(steps)
    errs = np.zeros(T)
    widths = np.zeros(T)
    q = init
    c_adj, C_int = 0.0, 0.0
    K_I = KI_FRAC * init
    hist: list[float] = []
    if arm.ctrl == "dtaci":
        qs = np.full(len(DT_GAMMAS), init)
        w = np.full(len(DT_GAMMAS), 1.0 / len(DT_GAMMAS))
        sig_mix = 1.0 / (2.0 * T)
    t0 = time.perf_counter()
    for t, st in enumerate(steps):
        s = st.scales[arm.scale] if arm.scale != "none" else np.ones_like(st.mu)
        z = np.abs(st.y - st.mu) / s
        # ---- threshold in use this step -------------------------------
        if arm.ctrl in ("static", "aci"):
            q_used = q
        elif arm.ctrl == "pi":
            q_used = q + _sat(C_int, t, K_I)
        elif arm.ctrl == "pid":
            fore = float(np.median(hist[-SC_WINDOW:])) if len(hist) >= SC_MIN else init
            q_used = fore + c_adj + _sat(C_int, t, K_I)
        else:                                           # dtaci
            q_used = float(np.dot(w, qs))
        q_used = max(q_used, 0.0)
        errs[t] = float((z > q_used).mean())
        widths[t] = float((2.0 * q_used * s).mean())
        # ---- state updates -------------------------------------------
        z_rec = float(np.quantile(z, 1.0 - arm.alpha))
        e = errs[t] - arm.alpha
        if arm.ctrl == "aci":
            q = max(q + GAMMA0 * e, 0.0)
        elif arm.ctrl == "pi":
            q = max(q + GAMMA0 * e, 0.0)
            C_int += e
        elif arm.ctrl == "pid":
            c_adj += GAMMA0 * e
            C_int += e
            hist.append(z_rec)
        elif arm.ctrl == "dtaci":
            # pinball loss for the (1-alpha)-quantile: undershooting the realised
            # score is weighted 1-alpha, overshooting alpha (Gibbs & Candes 2022)
            loss = np.where(z_rec > qs, (1.0 - arm.alpha) * (z_rec - qs),
                            arm.alpha * (qs - z_rec))
            w = w * np.exp(-DT_ETA * loss)
            w = w / w.sum()
            w = (1.0 - sig_mix * len(w)) * w + sig_mix     # uniform mixing
            errs_i = np.array([(z > qi).mean() for qi in qs])
            qs = np.maximum(qs + np.array(DT_GAMMAS) * (errs_i - arm.alpha), 0.0)
    return dict(err=errs, width=widths, Q_final=float(q if arm.ctrl != "dtaci"
                                                      else np.dot(w, qs)),
                loop_seconds=time.perf_counter() - t0)


def run_all_arms3(steps, inits, arms=None) -> dict:
    arms = ARMS3 if arms is None else arms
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
    # frontier evaluation for every non-frontier arm
    pts = [(out["arms"][n]["width_mean"], out["arms"][n]["excess_debt"])
           for n in FRONTIER3]
    out["frontier_points"] = [{"arm": n, "width": p[0], "excess_debt": p[1]}
                              for n, p in zip(FRONTIER3, pts)]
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


def build_inits3(val, arms=None) -> dict:
    arms = ARMS3 if arms is None else arms
    abs_r = np.abs(val["y"] - val["mu"])
    inits = {}
    for arm in arms:
        s = val["scales"][arm.scale] if arm.scale != "none" else np.ones_like(abs_r)
        inits[arm.name] = conformal_quantile(abs_r / s, arm.alpha)
    return inits


# =====================================================================
# 3. SIGNALS: heuristics, sampling scales, calibration
# =====================================================================
def heuristics_from_pack(pack):
    """dt_same and 1/(1+density) per query, from the padded pack (numpy)."""
    ot = pack["obs_time"].numpy(); ov = pack["obs_var"].numpy()
    om = pack["obs_mask"].numpy().astype(bool)
    qt = pack["q_time"].numpy(); qv = pack["q_var"].numpy()
    qm = pack["q_mask"].numpy().astype(bool)
    o_t, o_v = ot[om], ov[om]
    q_t, q_v = qt[qm], qv[qm]
    m = len(q_t)
    dt_same = np.ones(m); dens = np.zeros(m)
    if len(o_t):
        D = np.abs(o_t[None, :] - q_t[:, None])            # (m, n)
        same = (o_v[None, :] == q_v[:, None])
        Ds = np.where(same, D, np.inf)
        dmin = Ds.min(axis=1)
        dt_same = np.where(np.isfinite(dmin), dmin, 1.0)
        dens = (Ds <= EPS_WIN).sum(axis=1).astype(np.float64)
    return dt_same, 1.0 / (1.0 + dens)


@dataclass
class Step3:
    mu: np.ndarray
    y: np.ndarray
    raw: dict                      # raw signals per query
    scales: dict = field(default_factory=dict)


def forward_stream3(model, packs, device, head, bs, k_draw=K_DRAW,
                    mc_passes=MC_PASSES):
    """29 passes per record batch -> list[Step3] with raw signals."""
    import torch
    steps, t0 = [], time.perf_counter()
    for lo in range(0, len(packs), bs):
        chunk = packs[lo:lo + bs]
        batch = {k: torch.stack([p[k] for p in chunk]).to(device) for k in chunk[0]}
        qm = batch["q_mask"]
        with torch.no_grad():
            model.eval(); model.dec.mode = "mean"
            mu, _, sig = model(batch)
            sh = (0.5 * head(model.last_features).squeeze(-1).clamp(-8, 6)).exp() \
                if head is not None else None
            model.dec.mode = "poisson"
            pdraws = torch.stack([model(batch)[0] for _ in range(k_draw)])
            model.dec.mode = "mean"
            model.train()                       # dropout on; sample_train=False
            mdraws = torch.stack([model(batch)[0] for _ in range(mc_passes)])
            model.eval()
        kdr = pdraws.std(0); mcd = mdraws.std(0)
        for i in range(qm.shape[0]):
            m = qm[i]
            dt_same, densi = heuristics_from_pack(chunk[i])
            g = lambda x: x[i][m].float().cpu().numpy().astype(np.float64)
            raw = {"sigma": g(sig["sigma"]), "trS": np.sqrt(g(sig["trSigmaV"])),
                   "invlam": g(sig["U"]), "dtsame": dt_same, "dens": densi,
                   "kdraw": g(kdr), "mcdrop": g(mcd)}
            if sh is not None:
                raw["head"] = g(sh)
            steps.append(Step3(mu=g(mu), y=g(batch["q_val"]), raw=raw))
    return steps, time.perf_counter() - t0


def fit_signal_scale(sig_v, mu_v, y_v, rng):
    """CENTER-scale the signal (u = (sig-m)/sd), then a CRPS grid fit
    s = max(a*u + b, eps) on a fixed 20k subsample.  Centering matters: a signal
    with mean >> sd (e.g. the MC-dropout spread) would otherwise make even the
    smallest nonzero grid step overshoot the optimal overall level, and the fit
    would degenerate to a = 0 for perfectly informative signals.
    Returns (m, sd, a, b)."""
    from run_crps import gauss_crps
    m = float(np.mean(sig_v)); sd = max(float(np.std(sig_v)), 1e-12)
    idx = rng.choice(len(y_v), min(VAL_FIT_N, len(y_v)), replace=False)
    u = (sig_v[idx] - m) / sd
    mu, y = mu_v[idx], y_v[idx]
    err_sd = max(float(np.std(np.abs(y - mu))), 1e-12)
    best = (0.0, np.inf, 0.0)
    for a in np.linspace(0.0, 3.0, 61) * err_sd:
        su = a * u
        for b in np.linspace(0.1, 1.5, 43) * err_sd:
            c = float(gauss_crps(mu, np.maximum(su + b, 1e-6), y).mean())
            if c < best[1]:
                best = (float(a), c, float(b))
    return m, sd, best[0], best[2]


def attach_scales3(steps, calib, base_sigma_ab):
    """calib: key -> (m, sd, a, b); sigma keeps the CONF2 cached raw-signal (a,b)
    so B_sigma stays byte-identical to the registered runs."""
    a0, b0 = base_sigma_ab
    for st in steps:
        st.scales = {"sigma": a0 * st.raw["sigma"] + b0}
        for k, (m, sd, a, b) in calib.items():
            st.scales[k] = np.maximum(a * (st.raw[k] - m) / sd + b, 1e-6)
        if "head" in st.raw:
            st.scales["head"] = np.maximum(st.raw["head"], 1e-6)


def flatten3(steps):
    d = {"mu": np.concatenate([s.mu for s in steps]),
         "y": np.concatenate([s.y for s in steps]),
         "scales": {}}
    for k in steps[0].scales:
        d["scales"][k] = np.concatenate([s.scales[k] for s in steps])
    return d


# =====================================================================
# 4. ONE STREAM x ONE SEED
# =====================================================================
def run_stream3(args) -> dict:
    import torch
    from torch.utils.data import DataLoader

    pilot = _add_pilot_to_path(args.pilot_dir)
    print(f"pilot_e2: {pilot}", flush=True)
    from data_physionet import load_all, InterpolationDataset, VARS
    from run_crps import predict_all, fit_scale
    from run_cohort import load_setb

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    splits, mean, std = load_all(seed=0)
    ckpt = args.ckpt or checkpoint_for(args.seed, args.assets)
    model = load_model(ckpt, len(VARS), device)
    print(f"checkpoint: {ckpt}  device: {device}", flush=True)

    # frozen (a,b) for sigma: the CONF2 cached file, or refit identically
    calib_file = f"conf2_calib_physio_seed{args.seed}.json"
    va_ds = InterpolationDataset(splits["val"], mean, std, target_frac=FRAC_BASE,
                                 seed=args.seed, resample_each_epoch=False)
    va_dl = DataLoader(va_ds, batch_size=64)
    if os.path.exists(calib_file):
        c = json.load(open(calib_file)); a0, b0 = c["scale_fit"]; ref_mae = c.get("val_mae")
        print(f"sigma calibration (cached): a={a0:.4f} b={b0:.4f}", flush=True)
    else:
        mu_v0, y_v0, sig_v0 = predict_all(model, va_dl, device)
        a0, b0 = fit_scale(sig_v0["sigma"], mu_v0, y_v0)
        ref_mae = float(np.abs(mu_v0 - y_v0).mean())
        json.dump({"scale_fit": [a0, b0], "ckpt": ckpt, "val_mae": ref_mae},
                  open(calib_file, "w"))
        print(f"sigma calibration (fresh): a={a0:.4f} b={b0:.4f}", flush=True)

    head, head_info = (None, {"source": None})
    if not args.no_a6:
        tr_ds = InterpolationDataset(splits["train"], mean, std, target_frac=FRAC_BASE,
                                     seed=args.seed, resample_each_epoch=True)
        head, head_info = load_or_fit_head(model, tr_ds, device, args.seed, args.assets,
                                           fit=not args.no_fit_posthoc)

    # ---- validation: 29-pass signals + per-signal calibration ----------
    calib3_file = f"conf3_calib_seed{args.seed}.json"
    val_pool = zscore_pool(splits["val"], mean, std)
    val_packs = [pack_record2(r, FRAC_BASE, None, None,
                              np.random.RandomState(9000 + args.seed + i))
                 for i, r in enumerate(val_pool)]
    val_steps, vsec = forward_stream3(model, val_packs, device, head, args.bs)
    mu_v = np.concatenate([s.mu for s in val_steps])
    y_v = np.concatenate([s.y for s in val_steps])
    own_mae = float(np.abs(mu_v - y_v).mean())
    if ref_mae is not None:
        ratio = own_mae / max(ref_mae, 1e-12)
        print(f"val MAE guard: {own_mae:.4f} vs {ref_mae:.4f} ({ratio:.3f}x)", flush=True)
        if not 0.75 <= ratio <= 1.30:
            raise SystemExit(f"ABORT: packing disagrees ({ratio:.2f}x)")
    if os.path.exists(calib3_file) and not args.refit_calib:
        calib = {k: tuple(v) for k, v in json.load(open(calib3_file)).items()}
        print("signal calibrations (cached)", flush=True)
    else:
        rng = np.random.RandomState(4242 + args.seed)
        calib = {}
        for k in ("trS", "invlam", "dtsame", "dens", "kdraw", "mcdrop"):
            sig_v = np.concatenate([s.raw[k] for s in val_steps])
            calib[k] = fit_signal_scale(sig_v, mu_v, y_v, rng)
            print(f"  fit {k}: m {calib[k][0]:.4g} sd {calib[k][1]:.4g} "
                  f"a {calib[k][2]:.4f} b {calib[k][3]:.4f}", flush=True)
        json.dump(calib, open(calib3_file, "w"))
    attach_scales3(val_steps, calib, (a0, b0))
    inits = build_inits3(flatten3(val_steps))

    # ---- the stream (CONF2 plan, set-b pool) ---------------------------
    pool = load_setb(mean, std)
    plan, meta = stream_plan2(args.stream, pool, args.T, args.seed, len(VARS))
    rng = np.random.RandomState(60000 + 97 * args.seed)
    packs = [pack_record2(rec, f, d, tr, rng) for rec, f, d, tr in plan]
    steps, psec = forward_stream3(model, packs, device, head, args.bs)
    attach_scales3(steps, calib, (a0, b0))
    print(f"{len(steps)} record-steps, 29-pass forward {psec:.0f}s "
          f"(val {vsec:.0f}s)", flush=True)

    res = run_all_arms3(steps, inits)
    out = {"protocol": "HARDENING", "fingerprint": FINGERPRINT3,
           "stream": args.stream, "seed": args.seed, "T": len(steps),
           "shift_at": SHIFT_AT, "burn_in": BURN_IN, "checkpoint": ckpt,
           "posthoc_head": head_info, "stream_meta": meta,
           "sigma_ab": [a0, b0], "signal_calib": {k: list(v) for k, v in calib.items()},
           "warm_starts": inits, "constants": json.loads(_CONST3), **res}
    fn = f"results_conf3_{args.stream}_seed{args.seed}.json"
    json.dump(out, open(fn, "w"), indent=2)
    print_table3(out)
    print(f"CONF3_{args.stream}_SEED{args.seed}_DONE -> {fn}", flush=True)
    return out


def print_table3(out):
    print(f"\n--- {out['stream']} seed {out['seed']} ---")
    hdr = f"{'arm':14s} {'cov':>7s} {'width':>8s} {'exc_debt':>9s} {'worst':>7s} {'fr.ratio':>9s}"
    print(hdr); print("-" * len(hdr))
    for arm in ARMS3:
        m = out["arms"].get(arm.name, {})
        if "skipped" in m:
            print(f"{arm.name:14s}   skipped ({m['skipped']})"); continue
        fe = out["frontier_eval"].get(arm.name, {})
        r = fe.get("ratio")
        rs = "  --  " if arm.frontier else ("  n/a " if r is None else f"{r:7.3f}")
        print(f"{arm.name:14s} {m['coverage']:7.4f} {m['width_mean']:8.4f} "
              f"{m['excess_debt']:9.3f} {m['worst_drop']:7.4f} {rs:>9s}")
    print()


# =====================================================================
# 5. SUMMARIZE
# =====================================================================
def summarize(_a=None):
    R = {}
    for fn in sorted(glob.glob("results_conf3_*_seed*.json")):
        d = json.load(open(fn))
        R.setdefault(d["stream"], {})[d["seed"]] = d
    if not R:
        raise SystemExit("no results_conf3_*.json here")
    S = {"fingerprint": FINGERPRINT3, "streams": {}}
    for st in sorted(R):
        seeds = sorted(R[st])
        tab = {}
        for arm in ARMS3:
            rows = [R[st][s]["arms"].get(arm.name, {}) for s in seeds]
            if any("skipped" in r for r in rows):
                continue
            fe = [R[st][s]["frontier_eval"].get(arm.name, {}) for s in seeds]
            ratios = [f.get("ratio") for f in fe]
            good = [r for r in ratios if r is not None]
            tab[arm.name] = {
                "cov": [float(np.mean([r["coverage"] for r in rows])),
                        float(np.std([r["coverage"] for r in rows]))],
                "width": [float(np.mean([r["width_mean"] for r in rows])),
                          float(np.std([r["width_mean"] for r in rows]))],
                "excess_debt": [float(np.mean([r["excess_debt"] for r in rows])),
                                float(np.std([r["excess_debt"] for r in rows]))],
                "worst_drop": [float(np.mean([r["worst_drop"] for r in rows])),
                               float(np.std([r["worst_drop"] for r in rows]))],
                "frontier_ratios": ratios,
                "n_scorable": len(good),
                "n_ratio_lt1": sum(1 for r in good if r < 1.0),
                "median_ratio": (float(np.median(good)) if good else None),
            }
        S["streams"][st] = tab
        print(f"\n===== {st} (5-seed mean +- sd) =====")
        hdr = (f"{'arm':14s} {'cov':>7s} {'width':>15s} {'exc_debt':>17s} "
               f"{'med.ratio':>10s} {'<1':>5s}")
        print(hdr); print("-" * len(hdr))
        for name, v in tab.items():
            mr = "   --" if v["median_ratio"] is None else f"{v['median_ratio']:8.3f}"
            print(f"{name:14s} {v['cov'][0]:7.4f} {v['width'][0]:7.4f}+-{v['width'][1]:<6.4f} "
                  f"{v['excess_debt'][0]:8.3f}+-{v['excess_debt'][1]:<7.3f} {mr:>10s} "
                  f"{v['n_ratio_lt1']}/{v['n_scorable']}")
    json.dump(S, open("HARDENING_SUMMARY.json", "w"), indent=2)
    print("\nSUMMARY -> HARDENING_SUMMARY.json")
    return S


# =====================================================================
# 6. SELFTEST  (HARDENING.md section 2, four requirements)
# =====================================================================
def _synth3(T=2000, shift_at=1000, seed=0, informative=True, err_gain=2.0,
            track=1.0):
    rng = np.random.RandomState(seed)
    steps = []
    shift_at = 10**9 if shift_at is None else shift_at
    for t in range(T):
        m = rng.randint(25, 55)
        base = np.exp(rng.normal(0.0, 0.6, m))
        sh = t >= shift_at
        y = rng.normal(0.0, base * (err_gain if sh else 1.0))
        g = (1.0 + track * (err_gain - 1.0)) if sh else 1.0
        s_good = base * g * np.exp(rng.normal(0.0, 0.20, m))
        s_noise = np.exp(rng.normal(0.0, 0.6, m))
        st = Step3(mu=np.zeros(m), y=y, raw={})
        st.scales = {"sigma": s_good if informative else s_noise,
                     "head": s_good * np.exp(rng.normal(0.0, 0.4, m))}
        steps.append(st)
    return steps


def _synth3_val(seed=777, n=30000, informative=True):
    rng = np.random.RandomState(seed)
    base = np.exp(rng.normal(0.0, 0.6, n))
    y = rng.normal(0.0, base)
    s_good = base * np.exp(rng.normal(0.0, 0.20, n))
    return {"mu": np.zeros(n), "y": y,
            "scales": {"sigma": s_good if informative else np.exp(rng.normal(0, 0.6, n)),
                       "head": s_good * np.exp(rng.normal(0.0, 0.4, n))}}


def selftest3(_a=None) -> int:
    fails = []

    def check(name, cond, detail=""):
        print(f"  [{'ok ' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
        if not cond:
            fails.append(name)

    print(f"HARDENING selftest  (fingerprint {FINGERPRINT3})\n")
    arms = [a for a in ARMS3 if a.scale in ("none", "sigma", "head")]
    extra = [Arm3("X_aci_g20", "none", "aci"), Arm3("X_aci_g001", "none", "aci")]
    # give the probe experts their gammas by monkey-running them manually below

    print("1. shifted stream, fixed score: PID/DtACI implementations must behave")
    st = _synth3(seed=1)
    val = _synth3_val()
    inits = build_inits3(val, arms)
    out = run_all_arms3(st, inits, arms)
    A = out["arms"]
    for n in ("F_a10", "T_PI", "T_PID", "T_DtACI", "B_sigma", "BP_sigma_PID"):
        m = A[n]
        print(f"    {n:14s} cov {m['coverage']:.4f}  w {m['width_mean']:6.3f}  "
              f"debt {m['excess_debt']:8.3f}")
    check("T_PID beats plain ACI on excess debt (validates scorecaster+integrator)",
          A["T_PID"]["excess_debt"] < 0.5 * A["F_a10"]["excess_debt"],
          f"{A['T_PID']['excess_debt']:.2f} vs {A['F_a10']['excess_debt']:.2f}")
    check("T_PI also improves on plain ACI",
          A["T_PI"]["excess_debt"] < A["F_a10"]["excess_debt"],
          f"{A['T_PI']['excess_debt']:.2f} vs {A['F_a10']['excess_debt']:.2f}")
    check("T_DtACI beats plain gamma0 ACI after the shift",
          A["T_DtACI"]["excess_debt"] < A["F_a10"]["excess_debt"],
          f"{A['T_DtACI']['excess_debt']:.2f} vs {A['F_a10']['excess_debt']:.2f}")
    # DtACI vs its own best/worst expert, run as single-gamma ACI arms
    from copy import deepcopy
    best = None
    for g in (0.2, 0.001):
        import run_conf3_hardening as me
        saved = me.GAMMA0
        arm = Arm3(f"probe_{g}", "none", "aci")
        me_g = run_arm3.__globals__
        me_g["GAMMA0"] = g
        r = run_arm3(arm, st, inits["F_a10"])
        me_g["GAMMA0"] = saved
        m = metrics2(r)
        print(f"    single-gamma {g}: debt {m['excess_debt']:.2f}")
        if g == 0.2:
            best = m["excess_debt"]
    check("T_DtACI within 2x of its best single-gamma expert",
          A["T_DtACI"]["excess_debt"] <= 2.0 * best + 1.0,
          f"{A['T_DtACI']['excess_debt']:.2f} vs best {best:.2f}")

    print("\n2. shift-free control: every controller holds ~0.90")
    st0 = _synth3(T=1500, shift_at=None, seed=2)
    out0 = run_all_arms3(st0, build_inits3(_synth3_val(seed=778), arms), arms)
    covs = {n: out0["arms"][n]["coverage"]
            for n in ("F_a10", "T_PI", "T_PID", "T_DtACI", "B_sigma",
                      "BP_sigma_PI", "BP_sigma_PID")}
    print("    " + "  ".join(f"{k} {v:.3f}" for k, v in covs.items()))
    check("all controllers within [0.88, 0.92] on the control",
          all(0.88 <= v <= 0.92 for v in covs.values()))

    print("\n3. scale-zoo calibration transfers: informative beats frontier, noise does not")
    sti = _synth3(seed=3, track=1.0)
    outi = run_all_arms3(sti, build_inits3(_synth3_val(seed=779), arms), arms)
    fi = outi["frontier_eval"]["B_sigma"]
    stn = _synth3(seed=4, informative=False)
    outn = run_all_arms3(stn, build_inits3(_synth3_val(seed=780, informative=False), arms), arms)
    fn_ = outn["frontier_eval"]["B_sigma"]
    print(f"    informative ratio {fi['ratio'] if fi['ratio'] is None else round(fi['ratio'],3)} "
          f"| noise ratio {fn_['ratio'] if fn_['ratio'] is None else round(fn_['ratio'],3)}")
    check("informative scale beats the frontier",
          fi["scorable"] and fi["ratio"] < 0.5)
    check("noise scale does not",
          (not fn_["scorable"]) or fn_["ratio"] > 0.5)

    print("\n4. combination arm sanity: BP_sigma_PID no worse than plain B_sigma on debt")
    check("BP_sigma_PID debt <= 1.5 * B_sigma debt + 1 on the shifted stream",
          A["BP_sigma_PID"]["excess_debt"] <= 1.5 * A["B_sigma"]["excess_debt"] + 1.0,
          f"{A['BP_sigma_PID']['excess_debt']:.2f} vs {A['B_sigma']['excess_debt']:.2f}")

    print("\n" + ("SELFTEST3 PASSED" if not fails else f"SELFTEST3 FAILED: {fails}"))
    return 0 if not fails else 1


# =====================================================================
# 7. CLI
# =====================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stream", choices=STREAMS3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=T_STEPS)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--pilot-dir", default=None)
    ap.add_argument("--refit-calib", action="store_true")
    ap.add_argument("--no-a6", action="store_true")
    ap.add_argument("--no-fit-posthoc", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest3(args)
    if args.summarize:
        summarize(args); return 0
    if not args.stream:
        ap.error("need --stream / --summarize / --selftest")
    run_stream3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
