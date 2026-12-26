"""run_conf_stream.py -- the single new file of PROTOCOL_CONF (Levy-ACI kill-test).

Streams records past a FROZEN interpolation checkpoint, one deterministic pass
each, and runs all six conformal arms of PROTOCOL_CONF section 4 inside one
loop over the resulting per-query arrays.  Nothing here trains, fine-tunes or
refits the base model; the affine calibration (a,b) is fitted once on the
training-time validation split and then frozen, exactly as registered.

    Arm  Score                      Threshold            Step size
    A1   |y-mu|/s(q)                fixed val quantile   --
    A2   |y-mu|                     online               gamma0
    A3   |y-mu|                     online               gamma0/sqrt(t)
    A4   |y-mu|/s(q)                online               gamma0            <- ours
    A5   |y-mu|/s(q)                online               gamma0*(1+kappa*D_t)  <- ours
    A6   |y-mu|/s_head(q)           online               gamma0            (paid control)

with s(q) = a*sigmahat(q) + b, s_head(q) the post-hoc variance head, and

    D_t = clip( (lbar_{t-1} - log Lambda_t) / log 2, 0, D_max ),
    lbar_t = (1-rho)*lbar_{t-1} + rho*log Lambda_t.

Two-sided variants of A4/A5 (tracking both tails of z=(y-mu)/s at alpha/2) are
computed alongside and reported; the radius form is the registered headline.

MODES
    --stream {S0,S1,S2,S3,R1} --seed k   run one stream/seed -> results_conf_<stream>_seed<k>.json
    --score-gates                        score G1..G5 over the written JSONs -> GATES_CONF.json
    --selftest                           synthetic end-to-end check of the loop (no data, no torch)
    --check-assets                       report which checkpoints/data the requested run needs

The constants below are the pre-registered ones.  They are hashed into every
output JSON; if a number here is edited, the fingerprint changes and the gate
scorer refuses to mix runs from different fingerprints.

Owners: S. Chatzis, L. Papadoulas.  Registered 2026-08-18 (PROTOCOL_CONF).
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

# =====================================================================
# 1. PRE-REGISTERED CONSTANTS  (PROTOCOL_CONF sections 3-5; do not tune)
# =====================================================================
ALPHA = 0.10                 # target miscoverage; nominal coverage 1-alpha = 0.90
GAMMA0 = 0.02                # ACI step size, all online arms, no per-arm tuning
KAPPA = 2.0                  # evidence-gate gain
RHO = 0.01                   # EMA rate of the log-evidence baseline
D_MAX = 3.0                  # gate clip, in halvings
WINDOW = 100                 # rolling-coverage / rolling-width window
T_STEPS = 2000               # record-steps per stream
COV_BAND = (0.88, 0.92)      # an arm's width only counts inside this band
REC_BAND = (0.885, 0.915)    # recovery-time band
REC_HOLD = 50                # consecutive steps required inside REC_BAND
SEEDS = (0, 1, 2, 3, 4)
FRAC_BASE = 0.30             # pre-shift hidden-target rate
FRAC_SHIFT = 0.60            # post-shift hidden-target rate
DROP_VAR_FRAC = 0.40         # S2 sensor-dropout fraction of variables
N_MAX = 512                  # padded context length (matches the pilot loaders)
M_MAX = 384                  # padded query length; >= FRAC_SHIFT * N_MAX, never truncates
PASS_BS = 16                 # records per forward pass (passes only; the loop is CPU)

# Model config of the reused checkpoints (run_cohort_full.CFG / run_conformal.CFG).
CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)

# Implementation choices the protocol does not fix, registered here instead:
INIT_MODE = "warm"           # each online arm starts at ITS OWN split-conformal
                             # validation quantile (arm-neutral warm start)
ERR_POOLING = "mean"         # err_t = mean of the record's per-query miscoverage
                             # indicators (draft section 3.1), in [0,1]

_CONST_BLOB = json.dumps(dict(
    ALPHA=ALPHA, GAMMA0=GAMMA0, KAPPA=KAPPA, RHO=RHO, D_MAX=D_MAX, WINDOW=WINDOW,
    T_STEPS=T_STEPS, COV_BAND=COV_BAND, REC_BAND=REC_BAND, REC_HOLD=REC_HOLD,
    FRAC_BASE=FRAC_BASE, FRAC_SHIFT=FRAC_SHIFT, DROP_VAR_FRAC=DROP_VAR_FRAC,
    N_MAX=N_MAX, M_MAX=M_MAX, CFG=CFG, INIT_MODE=INIT_MODE, ERR_POOLING=ERR_POOLING,
), sort_keys=True)
FINGERPRINT = hashlib.sha256(_CONST_BLOB.encode()).hexdigest()[:12]

STREAMS = ("S0", "S1", "S2", "S3", "R1")
SHIFTED = {"S1", "S2", "R1"}          # abrupt shift at T/2 -> recovery time defined
GRADUAL = {"S3"}                      # ramp, no shift point
CONTROL = {"S0"}                      # do-no-harm


# =====================================================================
# 2. THE ONLINE LOOP  (pure numpy; no torch, no data -- unit-testable)
# =====================================================================
@dataclass
class Step:
    """One record-step of a stream, as seen by the conformal loop."""
    mu: np.ndarray          # (m,) predictions
    y: np.ndarray           # (m,) responses
    sigma: np.ndarray       # (m,) sigmahat(q), the free scale ingredient
    lam: np.ndarray         # (m,) Lambda_q, the free evidence
    s_head: np.ndarray | None = None   # (m,) paid post-hoc scale, if available
    s_sigma: np.ndarray | None = None  # (m,) a*sigmahat+b, filled by attach_scale


@dataclass
class Arm:
    """One row of PROTOCOL_CONF section 4."""
    name: str
    scale: str              # 'none' | 'sigma' | 'head'
    online: bool
    decay: bool = False     # gamma_t = gamma0 / sqrt(t)
    gate: bool = False      # gamma_t = gamma0 * (1 + kappa * D_t)
    two_sided: bool = False


ARMS = [
    Arm("A1_static_cp", "sigma", online=False),
    Arm("A2_aci_fixed", "none", online=True),
    Arm("A3_aci_decay", "none", online=True, decay=True),
    Arm("A4_sigma_aci", "sigma", online=True),
    Arm("A5_sigma_gate", "sigma", online=True, gate=True),
    Arm("A6_paid_scale", "head", online=True),
    Arm("A4t_two_sided", "sigma", online=True, two_sided=True),
    Arm("A5t_two_sided_gate", "sigma", online=True, gate=True, two_sided=True),
]


def scale_of(step: Step, kind: str) -> np.ndarray:
    if kind == "none":
        return np.ones_like(step.mu)
    if kind == "sigma":
        return step.s_sigma
    if kind == "head":
        return step.s_head
    raise ValueError(kind)


def evidence_drift(steps: list[Step]) -> np.ndarray:
    """D_t of PROTOCOL_CONF section 4 / draft eq. (5). Arm-independent, so it is
    computed once for the whole stream: D_t uses the EMA state BEFORE step t."""
    ell = np.array([float(np.log(np.maximum(s.lam, 1e-12)).mean()) for s in steps])
    D = np.zeros(len(ell))
    lbar = ell[0]                       # EMA initialised at the first record
    for t in range(len(ell)):
        D[t] = np.clip((lbar - ell[t]) / math.log(2.0), 0.0, D_MAX)
        lbar = (1.0 - RHO) * lbar + RHO * ell[t]
    return D


def run_arm(arm: Arm, steps: list[Step], D: np.ndarray, init: dict) -> dict:
    """Stream `steps` through one arm.  Returns per-step err/width traces."""
    T = len(steps)
    errs = np.zeros(T)
    widths = np.zeros(T)
    Qs = np.zeros(T)
    gammas = np.zeros(T)

    if arm.two_sided:
        lo, hi = init["lo"], init["hi"]
    else:
        Q = init["Q"]

    t0 = time.perf_counter()
    for t, st in enumerate(steps):
        s = scale_of(st, arm.scale)
        resid = st.y - st.mu

        if arm.two_sided:
            z = resid / s
            miss_lo = (z < lo).astype(np.float64)
            miss_hi = (z > hi).astype(np.float64)
            errs[t] = float(np.maximum(miss_lo, miss_hi).mean())
            widths[t] = float((s * (hi - lo)).mean())
            Qs[t] = 0.5 * (hi - lo)
        else:
            half = Q * s
            errs[t] = float((np.abs(resid) > half).mean())
            widths[t] = float((2.0 * half).mean())
            Qs[t] = Q

        if not arm.online:
            gammas[t] = 0.0
            continue

        g = GAMMA0
        if arm.decay:
            g = GAMMA0 / math.sqrt(t + 1)
        if arm.gate:
            g = GAMMA0 * (1.0 + KAPPA * D[t])
        gammas[t] = g

        if arm.two_sided:
            e_lo = float((resid / s < lo).mean())
            e_hi = float((resid / s > hi).mean())
            lo = lo - g * (e_lo - ALPHA / 2.0)
            hi = hi + g * (e_hi - ALPHA / 2.0)
            hi = max(hi, lo)              # a crossed pair is not an interval
        else:
            Q = Q + g * (errs[t] - ALPHA)
            Q = max(Q, 0.0)             # a negative radius is not an interval
    secs = time.perf_counter() - t0

    return dict(err=errs, width=widths, Q=Qs, gamma=gammas, loop_seconds=secs)


def rolling(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing mean; entries before the window is full are NaN."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def recovery_time(err: np.ndarray, shift_at: int) -> int | None:
    """Steps after `shift_at` until rolling coverage re-enters REC_BAND and stays
    inside for REC_HOLD consecutive steps.  None if it never does."""
    cov = 1.0 - rolling(err, WINDOW)
    inside = np.zeros(len(cov), bool)
    ok = ~np.isnan(cov)
    inside[ok] = (cov[ok] >= REC_BAND[0]) & (cov[ok] <= REC_BAND[1])
    for tau in range(0, len(cov) - shift_at - REC_HOLD + 1):
        seg = inside[shift_at + tau: shift_at + tau + REC_HOLD]
        if seg.all():
            return int(tau)
    return None


def arm_metrics(res: dict, shift_at: int | None) -> dict:
    err, width = res["err"], res["width"]
    T = len(err)
    cov_roll = 1.0 - rolling(err, WINDOW)
    w_roll = rolling(width, WINDOW)
    out = {
        "coverage": float(1.0 - err.mean()),
        "width_mean": float(width.mean()),
        "in_band": bool(COV_BAND[0] <= 1.0 - err.mean() <= COV_BAND[1]),
        "Q_final": float(res["Q"][-1]),
        "loop_seconds": float(res["loop_seconds"]),
    }
    if shift_at is not None:
        out["coverage_pre"] = float(1.0 - err[:shift_at].mean())
        out["coverage_post"] = float(1.0 - err[shift_at:].mean())
        out["width_pre"] = float(width[:shift_at].mean())
        out["width_post"] = float(width[shift_at:].mean())
        rec = recovery_time(err, shift_at)
        out["recovery_steps"] = rec                      # None = never recovered
        # Right-censored form used by G2: an arm that never re-enters the band is
        # charged the whole post-shift segment rather than being dropped from the
        # comparison (dropping it would score "A5 recovers, baselines never" -- the
        # strongest possible G2 win -- as a G2 failure).
        out["recovery_steps_censored"] = int(T - shift_at) if rec is None else int(rec)
        out["recovery_censored"] = rec is None
        post = w_roll[shift_at:]
        post = post[~np.isnan(post)]
        out["width_inflation"] = (float(post.max() / width[:shift_at].mean())
                                  if len(post) else None)
    else:
        half = T // 2
        out["coverage_first_half"] = float(1.0 - err[:half].mean())
        out["coverage_second_half"] = float(1.0 - err[half:].mean())
        out["width_first_half"] = float(width[:half].mean())
        out["width_second_half"] = float(width[half:].mean())
    return out


def run_all_arms(steps: list[Step], inits: dict, shift_at: int | None,
                 arms=None) -> dict:
    """The one loop of PROTOCOL_CONF section 4: every arm over the same passes."""
    arms = ARMS if arms is None else arms
    D = evidence_drift(steps)
    T = len(D)
    # Theorem 1's calendar-time gap is kappa*D_max*rho_T with rho_T the fraction
    # of GATED steps.  With the registered clip-at-zero, D_t > 0 roughly half the
    # time on ANY noisy stream, so rho_T alone is a loose read of the gate: the
    # exact constant in the weighted->calendar pass is the total weight deviation
    # sum_t |w_t - 1/T| with w_t = gamma_t / sum(gamma).  Both are reported.
    gam = GAMMA0 * (1.0 + KAPPA * D)
    w = gam / gam.sum()
    out = {"gate": {"D_mean": float(D.mean()),
                    "D_max_seen": float(D.max()),
                    "fired_frac": float((D > 0).mean()),            # rho_T as registered
                    "fired_frac_ge_half": float((D >= 0.5).mean()), # one real halving/2
                    "fired_frac_ge_one": float((D >= 1.0).mean()),  # a full halving
                    "rho_T_bound_term": float(KAPPA * D_MAX * (D > 0).mean()),
                    "weight_deviation": float(np.abs(w - 1.0 / T).sum()),
                    "trace_every_10": [float(v) for v in D[::10]]},
           "arms": {}, "traces": {}}
    for arm in arms:
        if arm.scale == "head" and steps[0].s_head is None:
            out["arms"][arm.name] = {"skipped": "no post-hoc head available"}
            continue
        res = run_arm(arm, steps, D, inits[arm.name])
        out["arms"][arm.name] = arm_metrics(res, shift_at)
        out["traces"][arm.name] = {
            "coverage_roll_every_10": [None if np.isnan(v) else float(v)
                                       for v in (1.0 - rolling(res["err"], WINDOW))[::10]],
            "width_roll_every_10": [None if np.isnan(v) else float(v)
                                    for v in rolling(res["width"], WINDOW)[::10]],
        }
    return out


# =====================================================================
# 3. INITIALISATION FROM THE VALIDATION SPLIT
# =====================================================================
def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """The ceil((n+1)(1-alpha))/n empirical quantile (split-conformal)."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(np.sort(scores)[min(k, n) - 1])


def build_inits(val: dict, arms=None) -> dict:
    """Warm start: every arm begins at its own split-conformal validation
    quantile, so no arm is handed a head start by the initialisation."""
    arms = ARMS if arms is None else arms
    abs_r = np.abs(val["y"] - val["mu"])
    q_abs = conformal_quantile(abs_r)
    q_sig = conformal_quantile(abs_r / val["s_sigma"])
    q_head = conformal_quantile(abs_r / val["s_head"]) if val.get("s_head") is not None else None
    z = (val["y"] - val["mu"]) / val["s_sigma"]
    lo = float(np.quantile(z, ALPHA / 2.0))
    hi = float(np.quantile(z, 1.0 - ALPHA / 2.0))
    inits = {}
    for arm in arms:
        if arm.two_sided:
            inits[arm.name] = {"lo": lo, "hi": hi}
        elif arm.scale == "none":
            inits[arm.name] = {"Q": q_abs}
        elif arm.scale == "sigma":
            inits[arm.name] = {"Q": q_sig}
        else:
            inits[arm.name] = {"Q": q_head if q_head is not None else 1.0}
    inits["_val_quantiles"] = {"abs": q_abs, "sigma": q_sig, "head": q_head,
                               "two_sided": [lo, hi]}
    return inits


# =====================================================================
# 4. TORCH SIDE: assets, passes, stream construction
# =====================================================================
def _add_pilot_to_path(pilot_dir: str | None) -> str:
    cands = []
    if pilot_dir:
        cands.append(pilot_dir)
    cands += [os.getcwd(),
              os.path.join(os.getcwd(), "pilot_e2"),
              os.path.abspath(os.path.join(os.getcwd(), "..", "levy-attention", "pilot_e2")),
              os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                           "levy-attention", "pilot_e2"))]
    for c in cands:
        if os.path.exists(os.path.join(c, "data_physionet.py")):
            if c not in sys.path:
                sys.path.insert(0, c)
            return c
    raise SystemExit("could not locate pilot_e2 (data_physionet.py); pass --pilot-dir")


def _find_asset(name: str, assets_dir: str | None) -> str | None:
    cands = []
    if assets_dir:
        cands.append(os.path.join(assets_dir, name))
    cands += [name,
              os.path.join("results_final", name),
              os.path.join("..", "results_final", name),          # cwd = pilot_e2/
              os.path.abspath(os.path.join(os.getcwd(), "..", "levy-attention",
                                           "results_final", name)),
              os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                           "levy-attention", "results_final", name))]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def checkpoint_for(seed: int, assets_dir: str | None) -> str:
    """Seed k -> ens_s{k}.pt (5 members, torch seeds 100..104, data split seed 0).
    Falls back to wow_base2.pt, which is the seed-0 base of the companion paper."""
    p = _find_asset(f"ens_s{seed}.pt", assets_dir)
    if p is None and seed == 0:
        p = _find_asset("wow_base2.pt", assets_dir)
    if p is None:
        raise SystemExit(f"no checkpoint for seed {seed} (looked for ens_s{seed}.pt)")
    return p


def load_model(ckpt: str, n_vars: int, device):
    import torch
    from model import PilotModel
    m = PilotModel(n_vars, **CFG).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.eval()
    m.dec.mode = "mean"
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def zscore_pool(recs, mean, std):
    """load_all()/load_ushcn() return RAW records; the z-score normally happens
    inside InterpolationDataset.__getitem__.  The stream builds its own packs, so
    it must apply the identical transform here -- otherwise every arm runs in raw
    sensor units while the frozen (a,b), fitted through InterpolationDataset, is
    in z-units.  (load_setb() already returns normalised records: do not reapply.)"""
    return [(t, v, ((x - mean[v]) / std[v]).astype(np.float32)) for t, v, x in recs]


def pack_record(rec, frac, drop_vars, rng, m_max=M_MAX, n_max=N_MAX):
    """One record -> padded tensors.  Targets are drawn from ALL observations at
    rate `frac`; `drop_vars` then removes those variables from the CONTEXT only
    (PROTOCOL_CONF S2: 'targets unchanged where defined')."""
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
    qt, qv, qx = t[tgt], v[tgt], x[tgt]

    def pad(a, size, dt):
        out = np.zeros(size, dt)
        out[:min(len(a), size)] = a[:size]
        return out

    b = {"obs_time": pad(ot, n_max, np.float32), "obs_var": pad(ov, n_max, np.int64),
         "obs_val": pad(ox, n_max, np.float32),
         "obs_mask": pad(np.ones(len(ot)), n_max, np.float32).astype(bool),
         "q_time": pad(qt, m_max, np.float32), "q_var": pad(qv, m_max, np.int64),
         "q_val": pad(qx, m_max, np.float32),
         "q_mask": pad(np.ones(len(qt)), m_max, np.float32).astype(bool)}
    return {k: torch.from_numpy(val) for k, val in b.items()}


def forward_stream(model, packs, device, head=None, bs=PASS_BS):
    """One deterministic pass per record, batched.  -> list[Step], pass seconds."""
    import torch
    steps, t0 = [], time.perf_counter()
    with torch.no_grad():
        for lo in range(0, len(packs), bs):
            chunk = packs[lo:lo + bs]
            batch = {k: torch.stack([p[k] for p in chunk]).to(device) for k in chunk[0]}
            mu, _, sig = model(batch)
            sh = None
            if head is not None:
                sh = (0.5 * head(model.last_features).squeeze(-1).clamp(-8, 6)).exp()
            qm = batch["q_mask"]
            for i in range(qm.shape[0]):
                m = qm[i]
                steps.append(Step(
                    mu=mu[i][m].float().cpu().numpy().astype(np.float64),
                    y=batch["q_val"][i][m].float().cpu().numpy().astype(np.float64),
                    sigma=sig["sigma"][i][m].float().cpu().numpy().astype(np.float64),
                    lam=sig["Lambda"][i][m].float().cpu().numpy().astype(np.float64),
                    s_head=None if sh is None else sh[i][m].float().cpu().numpy().astype(np.float64),
                ))
    return steps, time.perf_counter() - t0


def attach_scale(steps: list[Step], a: float, b: float) -> None:
    for st in steps:
        st.s_sigma = a * st.sigma + b


def flatten(steps: list[Step]) -> dict:
    d = {"mu": np.concatenate([s.mu for s in steps]),
         "y": np.concatenate([s.y for s in steps]),
         "s_sigma": np.concatenate([s.s_sigma for s in steps])}
    if steps[0].s_head is not None:
        d["s_head"] = np.concatenate([s.s_head for s in steps])
    else:
        d["s_head"] = None
    return d


# ---------------------------------------------------------------------
# post-hoc variance head (the PAID control, A6)
# ---------------------------------------------------------------------
def load_or_fit_head(model, tr_ds, device, seed, assets_dir, fit=True,
                     epochs=20, lr=1e-3, bs=64, prefix=""):
    """A6's scale.  posthoc_head.pt in the repo was fitted on wow_base2 features,
    so it only transfers to that checkpoint; for the ens_s{k} members a head is
    fitted here on FROZEN features (this is the paid arm -- its cost is the
    point of the comparison) and cached as posthoc_head_seed{k}.pt."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    head = nn.Sequential(nn.Linear(CFG["dim"], CFG["dim"]), nn.ReLU(),
                         nn.Linear(CFG["dim"], 1)).to(device)
    cached = _find_asset(f"{prefix}posthoc_head_seed{seed}.pt", assets_dir)
    if cached is None and seed == 0 and not prefix:
        cached = _find_asset("posthoc_head.pt", assets_dir)
    if cached is not None:
        head.load_state_dict(torch.load(cached, map_location=device))
        head.eval()
        print(f"[A6] loaded post-hoc head {cached}", flush=True)
        return head, {"source": cached, "fitted_here": False}
    if not fit:
        return None, {"source": None, "fitted_here": False,
                      "reason": "no cached head and --no-fit-posthoc"}

    print(f"[A6] fitting post-hoc head for seed {seed} "
          f"({epochs} epochs on frozen features)", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.time()
    for ep in range(epochs):
        tr_ds.set_epoch(ep)
        for batch in DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=2):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                mu, _, _ = model(batch)
                feat = model.last_features
            logv = head(feat).squeeze(-1).clamp(-8, 6)
            m = batch["q_mask"]
            nll = 0.5 * (logv + (mu - batch["q_val"]) ** 2 / logv.exp())
            loss = (nll * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    out = f"{prefix}posthoc_head_seed{seed}.pt"
    torch.save(head.state_dict(), out)
    return head, {"source": out, "fitted_here": True,
                  "fit_minutes": (time.time() - t0) / 60}


# ---------------------------------------------------------------------
# stream construction (PROTOCOL_CONF section 3)
# ---------------------------------------------------------------------
def stream_plan(stream: str, pool_a: list, pool_b: list | None, T: int, seed: int,
                n_vars: int):
    """-> (list of (record, frac, drop_vars), shift_at, meta).

    The record pool is smaller than T, so the stream cycles through a fresh
    permutation each pass and redraws the target mask at every visit; the
    number of passes is recorded.  ACI's guarantee is for arbitrary sequences,
    so cycling is admissible; it is reported, not hidden."""
    rng = np.random.RandomState(1000 + seed)
    shift_at = T // 2
    drop_vars = None
    if stream == "S2":
        k = int(round(DROP_VAR_FRAC * n_vars))
        drop_vars = np.sort(rng.choice(n_vars, k, replace=False))

    def cycle(pool, n):
        idx = []
        while len(idx) < n:
            idx.extend(rng.permutation(len(pool)).tolist())
        return [pool[i] for i in idx[:n]]

    if stream == "R1":
        if not pool_b:
            raise SystemExit("R1 needs the set-b pool")
        recs = cycle(pool_a, shift_at) + cycle(pool_b, T - shift_at)
        fracs = [FRAC_BASE] * T
        drops = [None] * T
        meta = {"pool_a": len(pool_a), "pool_b": len(pool_b),
                "passes_a": T / (2 * len(pool_a)), "passes_b": T / (2 * len(pool_b))}
    else:
        recs = cycle(pool_a, T)
        meta = {"pool": len(pool_a), "passes": T / len(pool_a)}
        if stream == "S0":
            fracs = [FRAC_BASE] * T
            drops = [None] * T
            shift_at = None
        elif stream == "S1":
            fracs = [FRAC_BASE] * shift_at + [FRAC_SHIFT] * (T - shift_at)
            drops = [None] * T
        elif stream == "S2":
            fracs = [FRAC_BASE] * T
            drops = [None] * shift_at + [drop_vars] * (T - shift_at)
            meta["dropped_vars"] = drop_vars.tolist()
        elif stream == "S3":
            fracs = [FRAC_BASE + (FRAC_SHIFT - FRAC_BASE) * t / max(T - 1, 1)
                     for t in range(T)]
            drops = [None] * T
            shift_at = None
        else:
            raise SystemExit(f"unknown stream {stream}")
    return list(zip(recs, fracs, drops)), shift_at, meta


# =====================================================================
# 5. ONE STREAM x ONE SEED
# =====================================================================
def run_stream(args) -> dict:
    import torch
    from torch.utils.data import DataLoader

    pilot = _add_pilot_to_path(args.pilot_dir)
    print(f"pilot_e2: {pilot}", flush=True)
    from data_physionet import load_all, InterpolationDataset, VARS
    from run_crps import predict_all, fit_scale

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ushcn = args.stream == "S3"
    if ushcn:
        from data_ushcn_interp import load_ushcn, N_VARS_USHCN
        splits, mean, std = load_ushcn(seed=args.seed)
        n_vars = N_VARS_USHCN
        ckpt = args.ckpt or _find_asset(f"ushcn_base_seed{args.seed}.pt", args.assets)
        if ckpt is None:
            raise SystemExit(
                "S3 needs a USHCN checkpoint (ushcn_base_seed{k}.pt). None was saved by\n"
                "the companion runs, so S3 is OPTIONAL: no PROTOCOL_CONF gate depends on\n"
                "it (G1/G3 use S1/S0, G2 uses S1+S2, G4 uses R1). Either supply one with\n"
                "--ckpt, or omit S3 and record nothing -- the registered gates are intact.")
    else:
        splits, mean, std = load_all(seed=0)   # split seed 0: the checkpoints' split
        n_vars = len(VARS)
        ckpt = args.ckpt or checkpoint_for(args.seed, args.assets)
    print(f"checkpoint: {ckpt}  device: {device}", flush=True)

    model = load_model(ckpt, n_vars, device)

    # ---- frozen calibration (a,b) on the validation split -------------
    # (a,b) is refitted here with the COMPANION's procedure (InterpolationDataset at
    # its default m_max=128, fit_scale by Gaussian CRPS on validation) so that the
    # frozen calibration is the one the parent submission reports.  The stream
    # itself packs up to M_MAX=384 queries so that the 60% arm of S1 is never
    # truncated.  Both use the same validation records; only the query cap differs.
    calib_file = f"conf_calib_{'ushcn' if ushcn else 'physio'}_seed{args.seed}.json"
    va_ds = InterpolationDataset(splits["val"], mean, std, target_frac=FRAC_BASE,
                                 seed=args.seed, resample_each_epoch=False)
    va_dl = DataLoader(va_ds, batch_size=64)
    ref_mae = None
    if os.path.exists(calib_file) and not args.refit_calib:
        _c = json.load(open(calib_file))
        a, b = _c["scale_fit"]
        ref_mae = _c.get("val_mae")
        print(f"calibration (cached): a={a:.4f} b={b:.4f}", flush=True)
    else:
        mu_v, y_v, sig_v = predict_all(model, va_dl, device)
        a, b = fit_scale(sig_v["sigma"], mu_v, y_v)
        ref_mae = float(np.abs(mu_v - y_v).mean())
        json.dump({"scale_fit": [a, b], "ckpt": ckpt, "val_mae": ref_mae},
                  open(calib_file, "w"))
        print(f"calibration (fresh):  a={a:.4f} b={b:.4f}  val MAE {ref_mae:.4f}",
              flush=True)

    # ---- A6's paid scale ----------------------------------------------
    head, head_info = (None, {"source": None})
    if not args.no_a6:
        tr_ds = InterpolationDataset(splits["train"], mean, std, target_frac=FRAC_BASE,
                                     seed=args.seed, resample_each_epoch=True)
        head, head_info = load_or_fit_head(model, tr_ds, device, args.seed,
                                           args.assets, fit=not args.no_fit_posthoc)

    # ---- validation arrays -> warm-start quantiles ---------------------
    val_pool = zscore_pool(splits["val"], mean, std)
    val_packs = [pack_record(r, FRAC_BASE, None,
                             np.random.RandomState(7000 + args.seed + i))
                 for i, r in enumerate(val_pool)]
    val_steps, _ = forward_stream(model, val_packs, device, head, args.bs)
    attach_scale(val_steps, a, b)
    val = flatten(val_steps)

    # Guard: the stream's own packing must reproduce the validation error of the
    # canonical InterpolationDataset path that (a,b) was fitted through.  A silent
    # mismatch here (a missing normalisation, a wrong split, a wrong checkpoint)
    # would leave every arm running in the wrong units while coverage still looked
    # fine, because ACI adapts to anything.
    if ref_mae is None:
        _mu, _y, _ = predict_all(model, va_dl, device)
        ref_mae = float(np.abs(_mu - _y).mean())
    own_mae = float(np.abs(val["y"] - val["mu"]).mean())
    ratio = own_mae / max(ref_mae, 1e-12)
    print(f"val MAE: stream path {own_mae:.4f} vs InterpolationDataset {ref_mae:.4f} "
          f"({ratio:.3f}x)", flush=True)
    if not 0.75 <= ratio <= 1.30:
        raise SystemExit(
            f"ABORT: the stream's packing disagrees with the calibrated path "
            f"({own_mae:.4f} vs {ref_mae:.4f}, {ratio:.2f}x). Something differs "
            f"between pack_record() and InterpolationDataset -- normalisation, "
            f"split, or checkpoint. Refusing to produce numbers.")

    inits = build_inits(val)
    print(f"warm-start quantiles: {inits['_val_quantiles']}", flush=True)

    # ---- the stream ----------------------------------------------------
    pool_a = zscore_pool(splits["test"], mean, std)
    pool_b = None
    if args.stream == "R1":
        from run_cohort import load_setb
        pool_b = load_setb(mean, std)          # already z-scored inside the loader
        print(f"set-b records: {len(pool_b)}", flush=True)

    plan, shift_at, meta = stream_plan(args.stream, pool_a, pool_b, args.T,
                                       args.seed, n_vars)
    rng = np.random.RandomState(50000 + 97 * args.seed)
    packs = [pack_record(rec, frac, drop, rng) for rec, frac, drop in plan]
    steps, pass_secs = forward_stream(model, packs, device, head, args.bs)
    attach_scale(steps, a, b)
    print(f"{len(steps)} record-steps, {sum(len(s.y) for s in steps)} queries, "
          f"{pass_secs:.1f}s of passes", flush=True)
    if shift_at is not None and (len(steps) - shift_at) < 2 * WINDOW:
        print(f"WARNING: only {len(steps)-shift_at} post-shift steps for a "
              f"{WINDOW}-step rolling window and a {REC_HOLD}-step hold; recovery "
              f"time and width inflation will be uninformative. Registered T is "
              f"{T_STEPS}.", flush=True)

    # ---- all arms, one loop --------------------------------------------
    res = run_all_arms(steps, inits, shift_at)

    out = {
        "protocol": "PROTOCOL_CONF", "fingerprint": FINGERPRINT,
        "stream": args.stream, "seed": args.seed, "T": len(steps),
        "shift_at": shift_at, "device": device, "checkpoint": ckpt,
        "scale_fit": [a, b], "posthoc_head": head_info,
        "stream_meta": meta, "pass_seconds": pass_secs,
        "n_queries": int(sum(len(s.y) for s in steps)),
        "queries_per_step_mean": float(np.mean([len(s.y) for s in steps])),
        "val_quantiles": inits["_val_quantiles"],
        "constants": json.loads(_CONST_BLOB),
        **res,
    }
    fn = f"results_conf_{args.stream}_seed{args.seed}.json"
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print_stream_table(out)
    print(f"CONF_{args.stream}_SEED{args.seed}_DONE -> {fn}", flush=True)
    return out


def print_stream_table(out: dict) -> None:
    print(f"\n--- {out['stream']} seed {out['seed']}  "
          f"(shift at {out['shift_at']}, gate fired {out['gate']['fired_frac']*100:.1f}% "
          f"of steps) ---")
    hdr = f"{'arm':22s} {'cov':>7s} {'width':>9s} {'w_post':>9s} {'recov':>7s} {'infl':>6s}"
    print(hdr); print("-" * len(hdr))
    for name, m in out["arms"].items():
        if "skipped" in m:
            print(f"{name:22s}   skipped: {m['skipped']}")
            continue
        rec = m.get("recovery_steps")
        print(f"{name:22s} {m['coverage']:7.4f} {m['width_mean']:9.4f} "
              f"{m.get('width_post', float('nan')):9.4f} "
              f"{('--' if rec is None else rec):>7} "
              f"{(m.get('width_inflation') or float('nan')):6.2f}"
              f"{'' if m['in_band'] else '   <- OUT OF BAND'}")
    print()


# =====================================================================
# 6. GATE SCORING  (PROTOCOL_CONF section 6)
# =====================================================================
def _load_results(pattern="results_conf_*_seed*.json") -> dict:
    R = {}
    fps = set()
    for fn in sorted(glob.glob(pattern)):
        d = json.load(open(fn))
        fps.add(d.get("fingerprint"))
        R.setdefault(d["stream"], {})[d["seed"]] = d
    if len(fps) > 1:
        raise SystemExit(f"results carry different constant fingerprints {fps}; "
                         "they were produced by different registrations -- refusing to mix")
    return R


def _per_seed(R, stream, arm, key):
    out = {}
    for seed, d in R.get(stream, {}).items():
        m = d["arms"].get(arm, {})
        if "skipped" in m:
            continue
        out[seed] = m.get(key)
    return out


def score_gates(args) -> dict:
    R = _load_results()
    if not R:
        raise SystemExit("no results_conf_*.json in this directory")
    have = {s: sorted(R[s].keys()) for s in R}
    G = {"fingerprint": FINGERPRINT, "streams_found": have, "gates": {}, "notes": []}

    def band_ok(stream, arm, seed):
        m = R[stream][seed]["arms"].get(arm, {})
        return bool(m.get("in_band", False))

    # ---- G1 (mandatory): on S1, A4 width <= 0.95 * A2 width, both in band, >=4/5
    g1 = {"rule": "S1: width(A4) <= 0.95*width(A2), both in coverage band, >=4/5 seeds",
          "per_seed": {}, "pass": False}
    if "S1" in R:
        wins = 0
        for seed in sorted(R["S1"]):
            w4 = R["S1"][seed]["arms"]["A4_sigma_aci"]["width_mean"]
            w2 = R["S1"][seed]["arms"]["A2_aci_fixed"]["width_mean"]
            ok = (w4 <= 0.95 * w2) and band_ok("S1", "A4_sigma_aci", seed) \
                 and band_ok("S1", "A2_aci_fixed", seed)
            wins += ok
            g1["per_seed"][seed] = {"w_A4": w4, "w_A2": w2, "ratio": w4 / w2, "ok": ok}
        g1["n_ok"] = wins
        g1["pass"] = wins >= 4
    else:
        G["notes"].append("G1 not scorable: S1 missing")
    G["gates"]["G1_scale"] = g1

    # ---- G2: on S1 and S2, recovery(A5) <= 0.6*min(recovery(A2),A3), >=4/5, no band violation
    g2 = {"rule": "S1 and S2: recovery(A5) <= 0.6*min(recovery(A2),recovery(A3)), "
                  ">=4/5 seeds each, A5 in band; recovery right-censored at the "
                  "post-shift segment length when an arm never re-enters the band, "
                  "and A5 must itself have recovered (not censored)",
          "per_stream": {}, "pass": False}
    ok_streams = []
    for stream in ("S1", "S2"):
        if stream not in R:
            G["notes"].append(f"G2 not scorable on {stream}: missing")
            continue
        wins, det = 0, {}
        for seed in sorted(R[stream]):
            A = R[stream][seed]["arms"]
            r5 = A["A5_sigma_gate"].get("recovery_steps")
            c5 = A["A5_sigma_gate"].get("recovery_steps_censored")
            c2 = A["A2_aci_fixed"].get("recovery_steps_censored")
            c3 = A["A3_aci_decay"].get("recovery_steps_censored")
            base = [c for c in (c2, c3) if c is not None]
            ok = (r5 is not None and base and c5 <= 0.6 * min(base)
                  and band_ok(stream, "A5_sigma_gate", seed))
            wins += ok
            det[seed] = {"recov_A5": r5, "recov_A5_censored": c5,
                         "recov_A2_censored": c2, "recov_A3_censored": c3,
                         "A2_never": A["A2_aci_fixed"].get("recovery_censored"),
                         "A3_never": A["A3_aci_decay"].get("recovery_censored"),
                         "ok": bool(ok)}
        g2["per_stream"][stream] = {"n_ok": wins, "pass": wins >= 4, "per_seed": det}
        ok_streams.append(wins >= 4)
    g2["pass"] = bool(ok_streams) and all(ok_streams) and len(ok_streams) == 2
    G["gates"]["G2_gate"] = g2

    # ---- G3 (mandatory): on S0, A4/A5 width within +1% of A2, coverage within 1 point
    g3 = {"rule": "S0: width(A4),width(A5) <= 1.01*width(A2) and |cov-cov(A2)| <= 0.01",
          "per_seed": {}, "pass": False}
    if "S0" in R:
        wins = 0
        for seed in sorted(R["S0"]):
            A = R["S0"][seed]["arms"]
            w2, c2 = A["A2_aci_fixed"]["width_mean"], A["A2_aci_fixed"]["coverage"]
            det, ok = {}, True
            for arm in ("A4_sigma_aci", "A5_sigma_gate"):
                w, c = A[arm]["width_mean"], A[arm]["coverage"]
                a_ok = (w <= 1.01 * w2) and (abs(c - c2) <= 0.01)
                det[arm] = {"width_ratio": w / w2, "cov_gap": c - c2, "ok": a_ok}
                ok &= a_ok
            wins += ok
            g3["per_seed"][seed] = {"detail": det, "ok": ok}
        g3["n_ok"] = wins
        g3["pass"] = wins >= 4
    else:
        G["notes"].append("G3 not scorable: S0 missing -- MANDATORY, run it")
    G["gates"]["G3_do_no_harm"] = g3

    # ---- G4: on R1, A4 or A5 beats A2 width by >=2% inside the band
    g4 = {"rule": "R1: min(width(A4),width(A5)) <= 0.98*width(A2), in band",
          "per_seed": {}, "pass": False}
    if "R1" in R:
        wins = 0
        for seed in sorted(R["R1"]):
            A = R["R1"][seed]["arms"]
            w2 = A["A2_aci_fixed"]["width_mean"]
            best, best_arm = None, None
            for arm in ("A4_sigma_aci", "A5_sigma_gate"):
                if A[arm]["in_band"] and (best is None or A[arm]["width_mean"] < best):
                    best, best_arm = A[arm]["width_mean"], arm
            ok = best is not None and best <= 0.98 * w2 and A["A2_aci_fixed"]["in_band"]
            wins += ok
            g4["per_seed"][seed] = {"best_arm": best_arm, "w_best": best, "w_A2": w2,
                                    "ratio": (best / w2) if best else None, "ok": bool(ok)}
        g4["n_ok"] = wins
        g4["pass"] = wins >= 4
    else:
        G["notes"].append("G4 not scorable: R1 missing")
    G["gates"]["G4_real_shift"] = g4

    # ---- G5: report only, no gate
    g5 = {"rule": "report A6 unconditionally; no gate", "per_stream": {}}
    for stream in sorted(R):
        rows = {}
        for seed in sorted(R[stream]):
            A = R[stream][seed]["arms"]
            a6 = A.get("A6_paid_scale", {})
            if "skipped" in a6:
                rows[seed] = a6
                continue
            rows[seed] = {"w_A6": a6["width_mean"], "w_A4": A["A4_sigma_aci"]["width_mean"],
                          "cov_A6": a6["coverage"],
                          "free_over_paid": A["A4_sigma_aci"]["width_mean"] / a6["width_mean"]}
        g5["per_stream"][stream] = rows
    G["gates"]["G5_free_vs_paid"] = g5

    # ---- decision rule (PROTOCOL_CONF section 6) -----------------------
    mandatory = g1["pass"] and g3["pass"]
    upgrade = g2["pass"] or g4["pass"]
    if not mandatory:
        verdict, action = "KILL", ("G1 and/or G3 failed. Write the negative result into "
                                   "the levy memory file next to BEV and REC; do not fill "
                                   "the draft's pending numbers.")
    elif upgrade:
        verdict, action = "FULL PAPER", ("G1 and G3 hold and (G2 or G4) holds. Fill the "
                                         "draft's \\pend{} numbers and add the "
                                         "rolling-coverage figure at the S1 shift point.")
    else:
        verdict, action = "SHORT PAPER", ("G1 and G3 hold, G2 and G4 do not. Scale-only "
                                          "claim; report the gate as a measured negative, "
                                          "as the companion did for its evidence factor.")
    G["verdict"] = verdict
    G["action"] = action

    with open("GATES_CONF.json", "w") as f:
        json.dump(G, f, indent=2)

    print("\n================ PROTOCOL_CONF GATES ================")
    for k, g in G["gates"].items():
        if k == "G5_free_vs_paid":
            print(f"{k:22s}  (report only)")
            continue
        mark = "PASS" if g.get("pass") else "fail"
        extra = f"  ({g.get('n_ok')}/5 seeds)" if "n_ok" in g else ""
        print(f"{k:22s}  {mark}{extra}")
    for n in G["notes"]:
        print(f"  ! {n}")
    print("-----------------------------------------------------")
    print(f"VERDICT: {verdict}")
    print(f"ACTION : {action}")
    print("=====================================================")
    print("GATES_DONE -> GATES_CONF.json")
    return G


# =====================================================================
# 7. SELFTEST -- the loop against a synthetic stream with a known answer
# =====================================================================
def _synth_stream(T=2000, shift_at=None, seed=0, informative=True, mean_shift=0.0,
                  err_gain=2.2, sighat_gain=1.2, lam_gain=0.4):
    """~40 queries per record.  sigma_true is heteroscedastic per query, so a
    scale CAN help; sigmahat tracks it with noise.  At the shift the error scale
    grows by err_gain while sigmahat only tracks sighat_gain of it (the realistic
    case -- a scale that tracked the shift perfectly would need no threshold
    adaptation at all), and the evidence falls by lam_gain, which is what the
    gate is supposed to see."""
    rng = np.random.RandomState(seed)
    shift_at = 10**9 if shift_at is None else shift_at
    steps = []
    for t in range(T):
        m = rng.randint(25, 55)
        sig_true = np.exp(rng.normal(0.0, 0.6, m))
        lam = np.exp(rng.normal(np.log(600.0), 0.3, m))
        gain_hat = 1.0
        if t >= shift_at:
            sig_true = sig_true * err_gain
            gain_hat = sighat_gain
            lam = lam * lam_gain
        mu = np.zeros(m)
        y = rng.normal(mean_shift * (t >= shift_at), sig_true)
        base = sig_true / (err_gain if t >= shift_at else 1.0)
        sighat = (base * gain_hat * np.exp(rng.normal(0.0, 0.25, m)) if informative
                  else np.exp(rng.normal(0.0, 0.25, m)))
        st = Step(mu=mu, y=y, sigma=sighat, lam=lam)
        st.s_sigma = sighat                                  # a=1, b=0 for the test
        st.s_head = sighat * np.exp(rng.normal(0.0, 0.4, m))
        steps.append(st)
    return steps, (None if shift_at >= T else shift_at)


def _synth_val(seed=1234, n=20000, informative=True):
    rng = np.random.RandomState(seed)
    sig_true = np.exp(rng.normal(0.0, 0.6, n))
    y = rng.normal(0.0, sig_true)
    sighat = (sig_true * np.exp(rng.normal(0.0, 0.25, n)) if informative
              else np.exp(rng.normal(0.0, 0.25, n)))
    return {"mu": np.zeros(n), "y": y, "s_sigma": sighat,
            "s_head": sighat * np.exp(rng.normal(0.0, 0.4, n))}


def selftest(_args=None) -> int:
    fails = []

    def check(name, cond, detail=""):
        print(f"  [{'ok ' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
        if not cond:
            fails.append(name)

    def table(A):
        for name, m in A.items():
            print(f"    {name:22s} cov {m['coverage']:.4f}  w {m['width_mean']:7.3f}  "
                  f"recov {m.get('recovery_steps')}"
                  f"{'' if m['in_band'] else '   OUT OF BAND'}")

    print("PROTOCOL_CONF selftest (synthetic stream, no data, no torch)")
    print(f"constants fingerprint {FINGERPRINT}\n")

    # -- 1. the G1 question, isolated: no shift, informative scale ---------
    print("1. shift-free, informative sigmahat  (the G1 comparison in clean conditions)")
    st1, _ = _synth_stream(T=3000, shift_at=None, seed=0)
    r1 = run_all_arms(st1, build_inits(_synth_val()), None)
    A1 = r1["arms"]; table(A1)
    check("A2 converges to nominal coverage", A1["A2_aci_fixed"]["in_band"],
          f"{A1['A2_aci_fixed']['coverage']:.4f}")
    check("A4 converges to nominal coverage", A1["A4_sigma_aci"]["in_band"],
          f"{A1['A4_sigma_aci']['coverage']:.4f}")
    check("A4 narrower than A2 at matched coverage (the G1 mechanism)",
          A1["A4_sigma_aci"]["width_mean"] < A1["A2_aci_fixed"]["width_mean"],
          f"{A1['A4_sigma_aci']['width_mean']:.3f} vs {A1['A2_aci_fixed']['width_mean']:.3f} "
          f"({A1['A4_sigma_aci']['width_mean']/A1['A2_aci_fixed']['width_mean']:.3f}x)")
    check("A6 (paid but noisier) no better than A4",
          A1["A6_paid_scale"]["width_mean"] >= A1["A4_sigma_aci"]["width_mean"],
          f"{A1['A6_paid_scale']['width_mean']:.3f} vs {A1['A4_sigma_aci']['width_mean']:.3f}")

    # -- 2. abrupt shift: static breaks, gate accelerates ------------------
    print("\n2. abrupt shift, scale tracks only part of it  (the G2 comparison)")
    st2, sh2 = _synth_stream(T=2000, shift_at=1000, seed=1)
    r2 = run_all_arms(st2, build_inits(_synth_val()), sh2)
    A2_ = r2["arms"]; table(A2_)
    print(f"    gate: rho_T {r2['gate']['fired_frac']:.3f}  "
          f"D>=1 {r2['gate']['fired_frac_ge_one']:.3f}  "
          f"D_mean {r2['gate']['D_mean']:.3f}  "
          f"weight-dev {r2['gate']['weight_deviation']:.3f}")
    check("A1 static CP loses coverage after the shift",
          A2_["A1_static_cp"]["coverage_post"] < 0.88,
          f"post {A2_['A1_static_cp']['coverage_post']:.4f}")
    check("D_t jumps at the shift point",
          np.mean(evidence_drift(st2)[sh2:sh2 + 5]) > 1.0,
          f"{np.mean(evidence_drift(st2)[sh2:sh2+5]):.3f} halvings")
    r5, r4 = A2_["A5_sigma_gate"].get("recovery_steps"), A2_["A4_sigma_aci"].get("recovery_steps")
    ra = A2_["A2_aci_fixed"].get("recovery_steps")
    cen = lambda a: A2_[a]["recovery_steps_censored"]
    print(f"    recovery (censored): A2 {cen('A2_aci_fixed')} A3 {cen('A3_aci_decay')} "
          f"A4 {cen('A4_sigma_aci')} A5 {cen('A5_sigma_gate')}")
    check("A5 (gated) actually recovers", r5 is not None, f"{r5}")
    check("the gate does not slow recovery down", r5 is not None and r4 is not None and r5 <= r4,
          f"A5 {r5} vs A4 {r4}")
    check("A5 recovers faster than the fixed-score baselines (the G2 shape)",
          cen("A5_sigma_gate") < min(cen("A2_aci_fixed"), cen("A3_aci_decay")),
          f"A5 {cen('A5_sigma_gate')} vs min(A2,A3) "
          f"{min(cen('A2_aci_fixed'), cen('A3_aci_decay'))}")
    check("A3 (decay) is the sluggish arm a late shift is supposed to expose",
          A2_["A3_aci_decay"]["coverage_post"] <= A2_["A2_aci_fixed"]["coverage_post"] + 1e-9,
          f"{A2_['A3_aci_decay']['coverage_post']:.4f} vs {A2_['A2_aci_fixed']['coverage_post']:.4f}")
    check("A4/A5 loop cost is within 5x of A2 (no extra passes)",
          A2_["A5_sigma_gate"]["loop_seconds"] < 5 * A2_["A2_aci_fixed"]["loop_seconds"] + 1e-3)

    # -- 3. do-no-harm ------------------------------------------------------
    print("\n3. do-no-harm: an uninformative scale must degrade to ACI, not below")
    st3, _ = _synth_stream(T=2000, shift_at=None, seed=2, informative=False)
    r3 = run_all_arms(st3, build_inits(_synth_val(informative=False)), None)
    A3_ = r3["arms"]
    print(f"    A2 w {A3_['A2_aci_fixed']['width_mean']:.3f}   "
          f"A4 w {A3_['A4_sigma_aci']['width_mean']:.3f}   "
          f"A5 w {A3_['A5_sigma_gate']['width_mean']:.3f}")
    check("A4 still hits nominal coverage with an uninformative scale",
          A3_["A4_sigma_aci"]["in_band"], f"{A3_['A4_sigma_aci']['coverage']:.4f}")
    # NOTE for the draft: a scale that is pure NOISE costs width (the normalised
    # score |e|/s has a heavier tail than |e| when s is independent of e), so
    # Levy-ACI degrades to slightly BELOW plain ACI in that limit, not exactly to
    # it.  Remark 1's "never below it" is exact only for a constant s.  G3's +1%
    # tolerance is therefore a real test, not a formality.
    ratio = A3_["A4_sigma_aci"]["width_mean"] / A3_["A2_aci_fixed"]["width_mean"]
    check("a pure-noise scale costs width but does not blow up (G3 is a real test)",
          1.0 <= ratio <= 1.15, f"{ratio:.3f}x  <- see NOTE on Remark 1")
    check("gate stays quiet in halvings on a shift-free stream",
          r3["gate"]["fired_frac_ge_one"] < 0.01,
          f"D>=1 on {r3['gate']['fired_frac_ge_one']*100:.2f}% of steps "
          f"(rho_T as registered: {r3['gate']['fired_frac']*100:.1f}%)")

    # -- 4. two-sided against a mean shift ---------------------------------
    print("\n4. two-sided variant against a mean shift")
    st4, sh4 = _synth_stream(T=2000, shift_at=1000, seed=3, mean_shift=2.0,
                             err_gain=1.0, sighat_gain=1.0)
    r4_ = run_all_arms(st4, build_inits(_synth_val()), sh4)
    A4_ = r4_["arms"]
    print(f"    radius  A4  cov {A4_['A4_sigma_aci']['coverage']:.4f} "
          f"w {A4_['A4_sigma_aci']['width_mean']:.3f}")
    print(f"    2-sided A4t cov {A4_['A4t_two_sided']['coverage']:.4f} "
          f"w {A4_['A4t_two_sided']['width_mean']:.3f}")
    check("two-sided narrower than the radius form under a mean shift",
          A4_["A4t_two_sided"]["width_mean"] < A4_["A4_sigma_aci"]["width_mean"],
          f"{A4_['A4t_two_sided']['width_mean']/A4_['A4_sigma_aci']['width_mean']:.3f}x")
    check("two-sided tracks a mean shift better than the radius form",
          A4_["A4t_two_sided"]["coverage"] > A4_["A4_sigma_aci"]["coverage"],
          f"{A4_['A4t_two_sided']['coverage']:.4f} vs {A4_['A4_sigma_aci']['coverage']:.4f}")

    # -- 5. mechanics -------------------------------------------------------
    print("\n5. mechanics")
    D = evidence_drift(st2)
    check("D_t is clipped to [0, D_max]", D.min() >= 0.0 and D.max() <= D_MAX + 1e-9)
    q = conformal_quantile(np.arange(1, 101).astype(float), 0.10)
    check("conformal quantile = ceil((n+1)(1-a))/n order statistic", q == 91.0, f"{q}")
    cov = 1.0 - rolling(np.zeros(300), WINDOW)
    check("rolling() masks the first W-1 entries",
          np.isnan(cov[:WINDOW - 1]).all() and not np.isnan(cov[WINDOW - 1:]).any())
    e = np.concatenate([np.ones(200) * 0.5, np.ones(800) * 0.10])
    rt = recovery_time(e, 0)
    check("recovery_time finds the first sustained re-entry", rt is not None and rt > 200,
          f"{rt} steps")
    check("recovery_time returns None when coverage never settles",
          recovery_time(np.ones(1000) * 0.5, 0) is None)
    check("an arm already inside the band recovers at tau=0",
          recovery_time(np.ones(1000) * 0.10, 200) == 0)
    check("recovery_time is undefined before the rolling window fills",
          recovery_time(np.ones(1000) * 0.10, 0) == WINDOW - 1,
          "shift_at must exceed WINDOW; the registered shift_at=T/2=1000 does")
    check("gate is arm-independent (same D for the same stream)",
          np.allclose(evidence_drift(st2), D))

    print("\n" + ("SELFTEST PASSED" if not fails else f"SELFTEST FAILED: {fails}"))
    return 0 if not fails else 1


# =====================================================================
# 8. CLI
# =====================================================================
def check_assets(args) -> None:
    pilot = _add_pilot_to_path(args.pilot_dir)
    print(f"pilot_e2            : {pilot}")
    for seed in SEEDS:
        p = _find_asset(f"ens_s{seed}.pt", args.assets)
        print(f"checkpoint seed {seed}   : {p or 'MISSING'}")
    print(f"wow_base2.pt        : {_find_asset('wow_base2.pt', args.assets) or 'MISSING'}")
    print(f"posthoc_head.pt     : {_find_asset('posthoc_head.pt', args.assets) or 'MISSING'}"
          f"   (seed-0/wow_base2 only; other seeds fit their own)")
    for seed in SEEDS:
        p = _find_asset(f"ushcn_base_seed{seed}.pt", args.assets)
        if p:
            print(f"USHCN seed {seed}        : {p}")
    print("USHCN checkpoints   : none were saved by the companion runs -> S3 is OPTIONAL")
    print("                      (no registered gate depends on S3)")
    print(f"set-a data          : {'present' if os.path.exists('data/physionet2012/set-a') else 'will download (~70MB)'}")
    print(f"set-b data (R1)     : {'present' if os.path.exists('data/physionet2012/set-b') else 'will download (~70MB)'}")
    print(f"constants           : fingerprint {FINGERPRINT}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stream", choices=STREAMS, help="which registered stream to run")
    ap.add_argument("--seed", type=int, default=0, help="seed k -> checkpoint ens_s{k}.pt")
    ap.add_argument("--T", type=int, default=T_STEPS, help="record-steps (registered: 2000)")
    ap.add_argument("--bs", type=int, default=PASS_BS, help="records per forward pass")
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt", default=None, help="override the checkpoint path")
    ap.add_argument("--assets", default=None, help="directory holding ens_s*.pt etc.")
    ap.add_argument("--pilot-dir", default=None, help="path to pilot_e2/")
    ap.add_argument("--refit-calib", action="store_true",
                    help="recompute (a,b) instead of using the cached file")
    ap.add_argument("--no-a6", action="store_true", help="skip the paid-scale arm entirely")
    ap.add_argument("--no-fit-posthoc", action="store_true",
                    help="do not fit a post-hoc head when none is cached (A6 is skipped)")
    ap.add_argument("--score-gates", action="store_true", help="score G1..G5 and stop")
    ap.add_argument("--selftest", action="store_true", help="synthetic check of the loop")
    ap.add_argument("--check-assets", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest(args)
    if args.check_assets:
        check_assets(args); return 0
    if args.score_gates:
        score_gates(args); return 0
    if not args.stream:
        ap.error("one of --stream / --score-gates / --selftest / --check-assets is required")
    run_stream(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
