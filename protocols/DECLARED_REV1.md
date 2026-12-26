# DECLARED_REV1 — pre-registration of the TMLR revision-1 re-evaluation

Declared 2026-09-27, before any data run. Runner: `run_rev1.py` (constants
fingerprint printed by `--selftest`; the scorer refuses to mix fingerprints).
Selftests (T1–T6) and the synthetic smoke run passed before this file was
committed. Any change to the constants after this date is a deviation and is
logged in §6 below with its reason.

## 0. Why

First TMLR review (Yes/Yes on the two criteria; five critical changes):
C1 role of the Poisson construction; C2 disagreement alone beats σ̂; C3 conformal
double use of validation; C4 both criteria on the same rows; C5 operator-level
deviation vs predictive uncertainty. This protocol supplies the measurements.
The theory (Proposition on local exchangeability, rank-dilution lemma, thinning
identity) is written independently of the outcomes below.

## 1. What is fixed

Protocol of the submitted Tables 3/4/5: PhysioNet-2012 set-a and USHCN
interpolation, 30% hidden targets, 70/15/15 record split by seed, seeds 0–4
(seed = split + masking + init), 60 epochs AdamW 3e-4, batch 64, ~0.7M
parameters, the submitted CFG (chan_axis, ε=(1/16,1/8), τ=0.5). Every row of
the new tables is re-measured in one run per seed: nothing is copied from the
submission. Expect the re-measured values to sit within the submitted seed
spread; a row outside it is reported as such, not tuned back.

Per (dataset, seed) the runner trains: Lévy base; cosine-softmax control (the
paper's matched control, same class); dot-product softmax control (R7);
Gaussian-NLL head; β-NLL head; 5-member ensemble; TNP-D. On the Lévy base it
fits DDU, the post-hoc variance head and last-layer Laplace, and reads the four
data-only heuristics. All signals are collected on **validation and test**.

Validation is split at the **record level** into halves A/B by a fixed RNG
(seed+12345). Where a scale is fitted and a conformal quantile taken, the fit
uses one half and the quantile the other, both orders reported.

## 2. Arms and what each reports

| Arm | What | Reported |
|---|---|---|
| R1 conformal | σ̂ scale (and every other scale): split A→B, B→A, parameter-free score \|y−μ\|/u (positive scales only), and the submitted double-use protocol kept for the appendix | coverage, median/mean width, interval score at 80/90/95 |
| R2 unified table | every estimator with a per-query scale, on its own error stream | Spearman, AUSE, calibrated CRPS, Gaussian coverage@80/90/95, conformal coverage/width/IS@90 |
| R3 softmax read-outs | on the cosine control AND the dot control: 1/Z, entropy, D, √D, 1/ESS_Kish, √(D/Z) (the transplanted rule), √(D Σα²) (Kish standard error); cross-model ranking (each model's signals against the other models' errors on the same queries) | as R2 + cross-model Spearman/AUSE |
| R4 dilution | x=log D, z=log U, ℓ=log\|e\|: s_x, s_z, r_x, r_z, ρ_xz, the lemma's predicted corr of the combined log-signal vs actual, and the Spearman ordering of D / U / √(DU) | per dataset and seed |
| R5 projection + decomposition | D_g = Σ_h g_hᵀΣ_V^h g_h with g = ∂μ/∂ā (one backward pass through the head), σ̂_g = √(Σ_h D_g,h φ(Λ_h)); scales s² = aD+bU+c for D∈{D_g, trΣ_V}, fitted by CRPS on validation (A/B refit for conformal) | as R2; A1 reliability (err² vs D_g deciles, residual correlation with U) |
| R6 thinning | keep each observation w.p. π∈{0.9,0.7,0.5,0.3}, 3 draws; ratio E[Λ^π]/(πΛ); also how trΣ_V and σ̂√π move | mean/median/q05/q95 of the ratio |
| R7 dot-product control | standard attention logits q·k/√d_h, same projections and recipe | its R3 read-outs, MAE parity |

## 3. Criteria (written before running; scored by `score_rev1.py`)

- **R1.** No success condition. Report what comes out. If the A/B coverage at 90%
  misses nominal by more than 1 point on any seed, that is a finding and is
  stated. Expectation (not a criterion): coverage unchanged within ±0.3 pt.
- **R2.** No success condition. The table is the deliverable.
- **R3.** "Operator ahead" iff Lévy σ̂ ≤ softmax √(D/Z) on AUSE **and** on
  calibrated CRPS in ≥3/5 seeds (own errors, same dataset). Otherwise the paper
  states: "the identity is a design principle any attention layer with a
  readable partition function can carry; the operator is the layer on which it is
  exact and sampleable, and the derivation that found it." Both wordings are
  written now. The cross-model result is reported either way. The Kish arms test
  the specific claim that normalised attention's own effective sample size
  discards absolute mass: if √(D Σα²) matches √(D/Z) on the sparse dataset, that
  claim is withdrawn.
- **R4.** Report the fraction of (dataset, seed) cells where the lemma's sign
  prediction agrees with the observed Spearman ordering. No threshold.
- **R5.** The decomposition scale becomes the paper's recommended scale **only if**
  it beats the σ̂ scale on CRPS **and** on conformal median width@90 (A/B, at
  nominal coverage) in ≥4/5 seeds on **both** datasets. Otherwise it stays an
  analysis (appendix). D_g vs trΣ_V: reported, no threshold.
- **R6.** Mean ratio within 1% of 1 at every π. Failure would indicate an
  implementation error (the identity is exact), not a finding.
- **R7.** Reported. If the transplanted rule ranks and calibrates on the dot
  control as well as on the cosine control, the bounded kernel is not an
  essential ingredient and the paper says so; if it fails there, the bounded
  kernel is named as an ingredient of the construction.

## 4. Four ways this can come out badly for the paper, and what is then written

1. √(D/Z) on the cosine control matches or beats Lévy σ̂ everywhere → the
   design-principle wording (R3), and the contribution is restated as
   derivation + exactness + sampler.
2. The decomposition scale loses → σ̂ stays; the Proposition still explains the
   regime split; the scale comparison goes to the appendix.
3. Conformal A/B coverage differs materially from the double-use numbers → the
   new numbers replace the old ones and the change is stated in the response.
4. The projected disagreement D_g ranks worse than trΣ_V → reported; the
   Proposition's linearisation is then named as the likely reason, and trΣ_V stays
   the paper's ranker.

## 5. Budget

PhysioNet ≈ 30–40 min/seed, USHCN ≈ 15–20 min/seed on an RTX 4090; total ≈ 4–5
GPU-hours, ≈ $3–4. No checkpoint from the submission is reused.

## 6. Deviations (append-only, dated)

- (none yet)
