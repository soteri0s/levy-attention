# HARDENING — declared analysis plan for the venue-hardening study
### (Lévy-ACI line, post-CONF2; descriptive, NO gates)

Declared: 2026-08-19, before any run of this study. Owners: S. Chatzis, L. Papadoulas.

## 0. Status and scope

This is **not** a third pre-registration with go/no-go gates — that door was closed
after CONF2 and stays closed. It is a declared analysis plan for a descriptive
study whose purpose is to answer the four questions a UAI/AISTATS reviewer would
ask of the existing material. Everything is reported whatever it shows; no verdict
is attached; the CONF/CONF2 gate records are untouched. Constants are still fixed
here, before the first run, because descriptive work is also capable of overfitting
its analysis.

## 1. Questions

- **Q1 (modern threshold-side baselines).** Does B_sigma's transient advantage at
  matched width survive against conformal PI / PID control (Angelopoulos, Candès &
  Tibshirani 2023) and DtACI expert aggregation (Gibbs & Candès 2022)? These adapt
  the *threshold* faster; ours adapts the *scale* pre-emptively.
- **Q2 (genericity of the scale).** Do cheap input-side scales — nearest
  same-variable time gap, inverse local density — reproduce the transient
  advantage? Do sampling-based scales from the same model (K-draw, MC-dropout)?
  Either answer strengthens the paper; the question is which claim it becomes.
- **Q3 (factor attribution).** σ̂ = √(trΣ_V · φ(Λ)). Which factor carries the
  transient effect: trΣ_V alone, 1/Λ alone, or only their product?
- **Q4 (complementarity).** Is scale-side + threshold-side adaptation additive?
  (σ̂-scaled score driven by the PI / PID controller.)

## 2. Design

Streams **C0, C1, C2, C4** of PROTOCOL_CONF2, unchanged (set-b pool, T=2000,
shift at 1000, burn-in 300, floor 0.90, window 100), seeds 0–4, same five frozen
PhysioNet checkpoints, same frozen (a,b) procedure. C3/USHCN is out of scope here
(the phenomenon under study needs a baseline transient, which USHCN lacks).

**Arms** (all α = 0.10 unless stated):

*Threshold-side, fixed score |y−μ|:*
- F(α′), α′ ∈ {0.10, 0.08, 0.06, 0.04, 0.02} — the frontier, as in CONF2
- T_PI — quantile tracking + saturated integrator
- T_PID — T_PI + scorecaster
- T_DtACI — expert aggregation over γ ∈ {0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2}

*Scale-side, ACI(γ₀) on |y−μ|/s(q), every s validation-calibrated by the
companion's CRPS affine fit (signal z-normalised on validation first; fit on a
fixed 20k-query subsample):*
- B_sigma — s from σ̂ (the arm under test, unchanged)
- Z_trS — s from √(trΣ_V) alone
- Z_invlam — s from 1/Λ alone
- Z_dtsame — s from the nearest same-variable time gap (data-only)
- Z_dens — s from 1/(1+count of same-variable context obs within ±1/16) (data-only)
- Z_kdraw — s from the std of 8 Poisson redraws of the model output (free, sampling)
- Z_mcdrop — s from the std of 20 train-mode-dropout passes (paid, sampling)
- B_paid — s from the post-hoc variance head (paid, learned), as in CONF2
- B_static — σ̂ scale, fixed threshold (no online update), as in CONF2

*Combinations:*
- BP_sigma_PI — σ̂ scale + PI controller
- BP_sigma_PID — σ̂ scale + PID controller

**Controller constants (fixed now).** Step γ₀ = 0.02 everywhere a single step size
appears. Per-record step score for PID/DtACI: the empirical (1−α)-quantile of the
record's per-query normalised scores. PI/PID integrator: r_t = K_I ·
tan(clip(C_t · log(t+2) / (C_sat (t+1)), ±1.45)) with C_t = Σ(err−α), K_I =
q_init/2, C_sat = 30. PID scorecaster: rolling median of the last 100 per-record
step scores. DtACI: weights ∝ exp(−η_w · pinball_α loss of each expert's threshold
against the realised step score), η_w = 2.0, uniform mixing σ = 1/(2T); output =
weighted mean of expert thresholds; each expert runs its own ACI feedback loop.
These are simplified but faithful implementations; the selftest below is required
to demonstrate their expected qualitative behaviour before any real run, and the
paper will describe exactly what was implemented.

**Metrics.** As PROTOCOL_CONF2 §5 (excess coverage debt as primary, worst_drop,
recovery censored, width). Every non-frontier arm is evaluated against the
fixed-score frontier at its own width (interpolation only, D_min = 1.0 as in
CONF2 §6, both not-scorable reasons reported).

**Readouts (declared).** Q1: frontier ratios of T_PI/T_PID/T_DtACI vs B_sigma, and
head-to-head (width, excess_debt, worst_drop) B_sigma vs T_PID. Q2/Q3: frontier
ratios of every Z_* arm; C0 width ratio vs F(0.10) for each (the width-tax
column). Q4: BP_* vs best of (B_sigma, T_PID) on both C0 width and shifted-stream
debt. 5-seed means ± sd; no thresholds, no verdicts.

**Selftest requirements (must pass before any data run).**
1. T_PID beats F(0.10) on excess debt on a synthetic abrupt shift (validates the
   scorecaster+integrator implementation — its entire reason to exist).
2. T_DtACI lands within the envelope of its best single-γ expert and clearly beats
   the worst (validates the aggregation).
3. All controllers hold long-run coverage ≈ 0.90 on a shift-free stream.
4. The scale-zoo path reproduces CONF2's calibration: an informative synthetic
   scale beats the frontier, a pure-noise scale does not.

## 3. Budget

One pod, ~1.5 GPU-hours, ≤ $1. 20 stream-runs (4 × 5). The per-record passes grow
from 1 to 29 (mean + 8 Poisson + 20 dropout); everything else is the same CPU loop.
