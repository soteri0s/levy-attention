# DECLARED_SOFTSCALE — pre-registered protocol for the softmax-analog σ̂ test
### (Lévy-ACI line, post-HARDENING; criteria fixed BEFORE any run)

Declared: 2026-08-23, before writing any result. Owner: S. Chatzis.
Companion records: HARDENING.md (declared plan), PROTOCOL_CONF2.md (streams,
metrics), results_conf3_* (the shelved study this test hardens or kills).

## 0. Why this test exists

The HARDENING study's strongest surviving positive is: the analytic Lévy scale
σ̂ = √(trΣ_V · φ(Λ)), driving a conformal PID controller (arm **BP_sigma_PID**),
beat the fixed-score width-matched frontier on every shifted stream, while every
rival scale tested — input heuristics (Z_dtsame, Z_dens), sampling scales
(Z_kdraw, Z_mcdrop), the paid learned head (B_paid) — failed to. That is the
result the "a new attention form gives capabilities you cannot get otherwise"
paper would rest on.

One rival was never tested, and it is the one a reviewer will name first: the
**softmax analog of σ̂**. `SoftmaxTimeAttention` (pilot_e2/levy_layer.py) already
exposes, for free, per query:

- `partition` = 1 / Σᵢ exp(logitᵢ)  — the softmax partition-function signal,
  structurally 1/Λ_soft (same functional as the Lévy U(q));
- `vdisp` = Σᵢ αᵢ‖vᵢ‖² − ‖Σᵢ αᵢvᵢ‖² — attention-weighted value dispersion,
  structurally trΣ_V.

So **σ̂_soft = √(vdisp · partition) = √(vdisp / Λ_soft)** is the exact
structural analog, computable from a softmax-trained trunk in the same single
forward pass. If σ̂_soft + PID reproduces the hardening result, the capability
is attention-general and the Lévy-specific claim dies. If it fails where σ̂
succeeds, the Lévy operator's analytic scale is load-bearing and the desired
paper exists. Either outcome is publishable; both are committed to below.

## 1. Design

**Models.**
- *Lévy side*: the five frozen PhysioNet checkpoints `ens_s0..4.pt`
  (torch seeds 100–104, data split seed 0), config
  `CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy", eps=0.0625,
  tau=0.5, chan_axis=True, eps_v=0.125)`. Untouched.
- *Softmax side*: five new controls `soft_s0..4.pt`,
  `CFG_SOFT = dict(dim=128, enc_layers=3, heads=4, variant="softmax")`
  (dropout 0.1 default, head_mode="point" — identical to the levy trunks).
  Trained with the **verbatim `train_pilot.train` recipe**: AdamW lr 3e-4,
  weight_decay 1e-4, cosine schedule, 60 epochs, batch 64, grad-clip 1.0,
  best-val checkpoint; torch seed 100+k, **data split seed 0** (identical
  protocol to how ens_s*.pt were produced); `InterpolationDataset` defaults
  (target_frac 0.3, resample_each_epoch on train).

**Streams.** C0, C1, C2, C4 of PROTOCOL_CONF2, unchanged: set-b pool, T=2000,
shift at 1000, burn-in 300, window 100, seeds 0–4, same `stream_plan2` /
`pack_record2` RNG seeding as CONF3. **Matched-pack identity**: both models are
forwarded on byte-identical packs (enforced by a hash check per stream×seed).
One mean pass per model per record — no sampling arms (that door was closed by
the AD sampling protocols and by HARDENING's Z_kdraw/Z_mcdrop).

**Arms** (α = 0.10; run separately per model, each on its own scores |y−μ|):

*Both sides:*
- F(α'), α' ∈ {0.10, 0.08, 0.06, 0.04, 0.02} — that model's own frontier
- T_PID — threshold-side SOTA control
- σ̂-scaled ACI: **B_sigma** (levy, s = a·σ̂+b) / **S_soft** (softmax,
  s = a·σ̂_soft+b), both calibrated by the identical `run_crps.fit_scale`
  CRPS grid on that model's own validation predictions (FRAC_BASE packing)
- σ̂ scale + PID: **BP_sigma_PID** (levy) / **SP_soft_PID** (softmax) —
  *the head-to-head under test*

*Softmax side extra rivals (zoo procedure, `fit_signal_scale` centered fit):*
- S_ent — entropy of the attention weights as scale
- S_part — partition signal alone (the Exp-3 baseline, analog of 1/Λ)

**Controller constants.** All of HARDENING.md §2 verbatim (γ₀=0.02, K_I, C_sat
=30, scorecaster window 100/min 10, warm starts from each arm's own validation
quantile). The levy σ̂ (a,b) is refit by the identical CONF2 procedure if the
cached calib file is absent on the pod (fresh-branch of run_stream3; same code
path, same seed).

**Metrics.** metrics2 of PROTOCOL_CONF2 §5 unchanged: excess coverage debt
(primary), worst_drop, width; every non-frontier arm scored against **its own
model's** frontier at its own width (interpolation only, D_min = 1.0). The
own-frontier normalization is the accuracy control: each model is asked "how
much better than threshold-only adaptation on *your* scores can you get", so a
weaker (or stronger) softmax forecaster does not mechanically win or lose.

**Readouts (declared).**
1. Primary: per shifted stream (C1, C2, C4), 5-seed mean ± sd of the frontier
   ratio (excess_debt / frontier debt at own width) of SP_soft_PID vs
   BP_sigma_PID, plus scorability counts.
2. C0: width ratio vs that model's F(0.10) (the width-tax column) for
   S_soft/SP_soft_PID vs B_sigma/BP_sigma_PID.
3. S_ent, S_part frontier ratios (the softmax zoo column).
4. Predictive parity: val MAE of each softmax seed vs its levy counterpart,
   disclosed in the results table whatever it shows.

## 2. Criteria (fixed now, before any run)

Let r_soft, r_levy be the 5-seed mean frontier ratios of SP_soft_PID and
BP_sigma_PID on a shifted stream (lower = better; < 1 beats the frontier).
"Scorable" as defined by CONF2 §6.

- **K-GENERAL (the Lévy-specific claim dies).** On ≥ 2 of the 3 shifted
  streams: SP_soft_PID is scorable and r_soft ≤ max(1.0, 1.5 · r_levy).
  Meaning: the softmax analog reproduces the hardening (beats its own frontier,
  or lands within 1.5× of the Lévy arm's ratio). Consequence, committed now:
  the scale-conditioned conformal PID capability is **attention-general**; the
  "only the Lévy form gives you this" framing is withdrawn for this result and
  the salvage paper is "attention-analytic scales harden conformal PID"
  (both operators credited, σ̂_soft in the headline).
- **K-LEVY (the Lévy scale is load-bearing).** Softmax parity guard holds
  (mean softmax val MAE ≤ 1.10 × mean levy val MAE) AND on ≥ 2 of the 3
  shifted streams either r_soft > 3 · r_levy, or SP_soft_PID sits at/above its
  frontier (r_soft ≥ 1) while BP_sigma_PID beats its own (r_levy < 1), or
  SP_soft_PID is unscorable while BP_sigma_PID is scorable-and-better.
  Consequence: σ̂_soft joins the failed-rival table and the desired paper
  ("a capability the softmax analog cannot deliver") exists.
- **UNRESOLVED-ACC.** K-LEVY pattern but parity guard fails (softmax trunks
  > 10% worse val MAE): reported as unresolved — the failure could be the
  forecaster, not the scale. No claim either way.
- **MIXED.** Anything else: reported per-stream with no verdict; whichever
  paper is written must print the full table.

BP_sigma_PID's own numbers are **re-computed in this same harness** (1-pass
forward, reduced arm set) rather than copied from the CONF3 JSONs, so the
head-to-head shares every implementation detail. If the re-run disagrees
qualitatively with the recorded CONF3 result (BP_sigma_PID no longer beats its
frontier on the shifted streams), that is reported first and the comparison is
moot — declared now as **REGRESSION** outcome.

## 3. Selftests (must pass before any paid run)

1. **Signal path**: PilotModel(variant="softmax") forward on a random pack
   yields finite `partition`/`entropy`/`vdisp`; σ̂_soft finite, positive,
   non-constant.
2. **Harness**: with the conf4 arm set on the conf3 synthetic-stream selftest,
   an informative synthetic scale + PID beats the frontier and a pure-noise
   scale does not; T_PID beats F(0.10) on debt under an abrupt shift; all
   controllers hold ≈0.90 coverage shift-free.
3. **Matched packs**: the two models' pack streams hash identically.
4. **End-to-end smoke** (CPU, --fast-trained softmax, T=60): all arms produce
   finite metrics, frontier eval runs, JSON round-trips.

## 4. Budget and kill criteria

One pod, ≤ **$5** total (the dominant cost is 5 × ~1 GPU-h softmax training;
streams are 1-pass and minutes). Kill: (a) if seed-0 softmax training exceeds
2.5 GPU-h, abort, report cost overrun; (b) if selftests fail on the pod,
nothing is launched; (c) any deviation from this file is recorded as a numbered
DEVIATION in RESULTS_SOFTSCALE.md before results are read.
