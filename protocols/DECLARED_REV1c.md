# DECLARED_REV1c — does the operator's edge grow with sparsity?

Declared 2026-09-28 (early morning, Nicosia), after RESULTS_REV1.md §4 (REV1b) and
before any data run. Runner `run_rev1c.py` (fingerprint printed by `--selftest`),
scored by `score_rev1c.py` against the REV1/REV1b JSONs for the ρ = 0 column.

## Question

REV1b found that the projected read-out D_g transfers to the cosine-softmax
control: the control is ahead on dense PhysioNet (5/5 seeds) and the Lévy layer
is ahead on sparse USHCN (4/5 on AUSE, 5/5 on width, by 0.008 and 11%). rev4
states this as "a small, consistent edge in the sparse regime". That is a claim
about coverage, made from two datasets that differ in many other ways. This
protocol tests it as a prediction: thin the context of *both* datasets at
increasing rates and ask whether the Lévy layer's edge over its row-normalised
sibling grows with sparsity.

## What is run

- Datasets: PhysioNet 2012 set-a interpolation and USHCN interpolation, the
  REV1 record splits and target masks (seed-identical). Seeds 0–4.
- Context thinning ρ ∈ {0.3, 0.5, 0.7}: after the 30% targets are drawn exactly
  as in REV1 (same RNG stream, so the target set and its ground truth are
  identical to REV1 at every ρ), a fraction ρ of the *remaining* context points
  is dropped, in training (resampled each epoch) and in validation/test (fixed).
  ρ = 0 is REV1 (Lévy) and REV1b (control) and is not rerun. This is a
  stationary sparse regime (train and test thinned alike), not a shift.
- Models per (dataset, ρ, seed): the Lévy model and the cosine-softmax control,
  REV1 recipe (60 epochs, AdamW 3e-4, batch 64), same initialisation seeds.
- Read-outs: Lévy — σ̂, tr Σ_V, 1/Λ, D_g, σ̂_g, and the decomposition scale
  s² = aD_g + b/Λ + c; control — D, √(D/Z), D_g, σ̂_g (projected transplant).
  Scored on own errors under both criteria (Spearman, AUSE, calibrated CRPS,
  Gaussian cov@90, split-conformal A/B width@90), exactly as REV1. Cross-model
  D_g both ways on the identical test queries. Per ρ: mean context size per
  record, median test Λ_q of the Lévy model, and both models' test MAE.

## Criteria (written before running)

- **K1 (the edge scales with sparsity).** Δ(ρ) = mean over seeds of
  AUSE(control D_g) − AUSE(Lévy D_g), own errors, with Δ(0) from REV1/REV1b.
  Verdict per dataset: "the operator's edge grows with sparsity" iff
  Δ(0.7) > Δ(0) and the Lévy layer is ahead at ρ = 0.7 in ≥ 4/5 seeds. The
  width@90 analogue is reported with per-seed counts, no threshold. If the
  verdict holds on both datasets, rev4 states the sparse-regime edge as a
  scaling property confirmed within each dataset. If it holds on neither, the
  edge is stated as a per-dataset observation on USHCN only and the phrase
  "sparse regime" is qualified accordingly. A split is reported as a split.
- **K2 (accuracy under sparsity).** MAE(control)/MAE(Lévy) per ρ. Reported.
- **K3 (the evidence factor under sparsity).** The fitted b/a of the
  decomposition scale per ρ, and σ̂_g vs D_g on AUSE (per-seed wins) per ρ.
  Proposition 2(iii) expects the bias proxy to gain weight as coverage thins.
  Reported, no threshold.
- **K4 (the regime split inside one dataset).** Spearman of 1/Λ_q with |error|
  per ρ on PhysioNet. Expectation: rises from ≈ 0.07 at ρ = 0. Reported.

## Budget

2 datasets × 3 rates × 5 seeds × 2 models = 60 trainings on thinned contexts,
≈ 3–4 h on one A40, ≈ $2.

## Deviations (append-only, dated)

- (none yet)
