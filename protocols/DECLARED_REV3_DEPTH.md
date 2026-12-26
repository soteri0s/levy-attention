# DECLARED_REV3_DEPTH — does the operator stack, and where does the read-out live?

Declared 2026-11-03 (evening, Nicosia), in response to Reviewer 4edw ("Transformers are
rarely deployed in a single layer. Do the results change significantly if we consider Lévy
attention applied over multiple layers?"), before any runner was written and before any data
run. Runner `run_rev3_depth.py` (fingerprint printed by `--selftest`), scorer
`score_rev3_depth.py`. The ρ = 0 Lévy and cosine-control rows come from the REV1/REV1b arrays
and are not rerun.

## Question

Every result in rev5 places the operator in one cross-attention decode layer on top of three
dot-product softmax self-attention blocks (§5.1). The reviewer asks what changes when the
operator is used in several layers. Two things could change: the accuracy of the model, and the
quality of the read-out. A third question is where, in a stack, the read-out should be taken
from.

## What the theory says before the run (predictions, written down to be tested)

- P1 (definition). The operator uses key positions only; a query enters through the kernel. As
  self-attention it is the same layer with q = k = the tokens, positions s_i = (t_i, c_i). No
  new object is defined.
- P2 (identities). Theorems 1–2 hold at every Lévy layer, conditionally on that layer's inputs.
  The thinning identity (Proposition 2) is exact at the first Lévy layer, whose keys are the raw
  token embeddings; at any deeper Lévy layer the keys are functions of the whole context and move
  under thinning, so E[Λ^R] = π Λ holds only approximately there. We expect the deviation to grow
  with depth.
- P3 (where the signal lives). The transplant of §5.3 showed that over pre-blended tokens the
  evidence factor keeps rank only in the sparse regime. A Lévy encoder block blends tokens
  further. We therefore expect the read-outs taken at encoder layers to rank error worse than the
  same read-outs taken at the decode layer, and the decode-layer read-out to keep its quality
  whether the encoder is Lévy or softmax.
- P4 (accuracy). Open. The one-layer swap costs 2.0% (PhysioNet) and 0% (USHCN) against the
  cosine control. Four swaps could compound or be absorbed by the residual stream.

## What is run

- Datasets: PhysioNet 2012 set-a interpolation and USHCN interpolation, the REV1 record splits
  and target masks (seed-identical). Seeds 0–4.
- Models per (dataset, seed), REV1 recipe (60 epochs, AdamW 3e-4, batch 64), same
  initialisation seeds, dim 128, 4 heads, 3 encoder blocks, grid 16×8, τ = 0.5:
  - A0: the paper's model (dot-softmax ×3 + Lévy decode). Not rerun (REV1).
  - A1: Lévy in all three encoder blocks + Lévy decode ("Lévy throughout"). Encoder blocks keep
    the pre-norm/residual/MLP structure of `EncBlock`; only `nn.MultiheadAttention` is replaced by
    `LevyTimeAttention(q_feat = k_feat = x, k_time = obs_time, key_mask = obs_mask)`, mean path,
    chan_axis = True.
  - A2: Lévy in the last encoder block only + Lévy decode (two Lévy layers, the minimal stack).
  - C1: cosine-softmax (`SoftmaxTimeAttention`) in all three encoder blocks + cosine decode. The
    matched control of A1: same bounded kernel, row-normalised.
  - C0: the paper's cosine control (dot-softmax ×3 + cosine decode). Not rerun (REV1b).
- Read-outs at the decode layer, every model: σ̂, tr Σ_V, 1/Λ, D_g, σ̂_g and the decomposition
  scale s² = a D_g + b/Λ + c (Lévy); D, √(D/Z), D_g (controls). Scored on own errors under both
  criteria exactly as REV1 (Spearman, AUSE, calibrated CRPS, Gaussian cov@90, record-level
  conformal width@90, split A→B).
- Read-outs at encoder layer ℓ ∈ {1, 2, 3} (A1; ℓ = 3 for A2): per token i, Λ_i^{(ℓ)} and
  tr Σ_V,i^{(ℓ)} (head means), both with and without the self term (κ(q_i, k_i) = e^{√d} is the
  largest term of every row; the variant subtracts τ e^{√d} from Λ_i). Carried to the query by
  the decode layer's own normalised weights, Λ̄_q^{(ℓ)} = Σ_i p_i Λ_i^{(ℓ)} with p_i the decode
  intensity mass of token i, likewise for the dispersion. Scored (a) as rankers of |error| on
  their own, (b) as extra terms b_ℓ / Λ̄^{(ℓ)} in the decomposition scale fit, non-negative,
  each divided by its calibration median, reporting the fitted weights.
- Thinning identity per Lévy layer (A1): the REV1 thinning check (π ∈ {0.9, 0.7, 0.5, 0.3},
  3 draws) with the thinned context re-encoded, reporting mean Λ^{(ℓ),R} / (π Λ^{(ℓ)}) at every
  layer including the decode layer, and the same ratio with the keys frozen at their unthinned
  values (which is what the identity literally states).
- Per model: test MAE, wall-clock of one forward pass at the REV1 batch, parameter count.

## Criteria (written before running)

- K1 (accuracy under depth). MAE(A1)/MAE(A0), MAE(A2)/MAE(A0), MAE(A1)/MAE(C1), per dataset,
  mean and per-seed. Reported; the paper states the measured cost of the stack as it states the
  5.6% of one layer. No threshold.
- K2 (the decode read-out survives depth) — the answer to the reviewer's question. Verdict
  "the results do not change" per dataset iff, for D_g at the decode layer of A1 against A0, the
  seed-mean AUSE is within 0.02 and the seed-mean width@90 within 5%, with A1 not behind A0 in
  more than 3 seeds of 5 on either. Same comparison for A2. The matched comparison A1 vs C1 is
  reported with per-seed counts, no threshold; if C1 is ahead on PhysioNet and A1 on USHCN the
  regime rule of §5.4 holds at depth and is stated so.
- K3 (where the read-out lives). Per dataset, AUSE of D_g-type read-outs at encoder layers
  ℓ = 1, 2, 3 against the decode-layer D_g of the same model. Prediction P3 holds iff every
  encoder-layer read-out is behind the decode-layer read-out in ≥ 4 seeds of 5 on both datasets.
  The fitted b_ℓ of the extended scale are reported: P3 further predicts b_ℓ = 0 on PhysioNet and
  at most small weight on USHCN. If an encoder-layer read-out beats the decode one, P3 is false
  and the paper reports the layer that wins.
- K4 (the thinning identity at depth). Ratio Λ^{(ℓ),R}/(π Λ^{(ℓ)}) per layer and rate.
  Expectation: within 1% at the first Lévy layer with keys re-encoded (there is nothing upstream
  to re-encode), within 1% at every layer with frozen keys, and a growing deviation with depth
  under re-encoding. Reported; it decides how Proposition 2 is worded for stacks.
- K5 (optional, the dense-regime gap; Reviewer 4edw's third point). A0 with grid 32×16
  (ε = (1/32, 1/16)), PhysioNet only, 5 seeds. Prediction: the gap to C0 on D_g AUSE (0.396 vs
  0.355) narrows as cell occupancy falls but does not close, because the control's covariance
  uses exact per-key weights and the operator's a cell-blended field. Reported, no threshold.
  Table 11 (16×16: 0.378 vs 0.394 at 16×8, one seed) is the prior.

## What the paper does with the outcome

- K2 passes on both datasets: a new half-page "Depth" paragraph in §5.7 (Ablations) with one
  table (MAE ratio, decode D_g AUSE/width for A0/A1/A2/C1, encoder-layer read-outs, thinning
  ratios), and the Limitations sentence "the evidence is confined to a single cross-attention
  decode layer" is removed. The recommendation becomes: stack freely, read at the layer that
  touches the observations.
- K2 fails on either dataset: the same table, and the paper states single-layer placement as the
  recommended design with the measured reason.
- A split is reported as a split.

## Budget

2 datasets × 5 seeds × 3 new models (A1, A2, C1) = 30 trainings, plus 5 for K5. Lévy
self-attention costs ≈ 1.7× a softmax layer (§5.5), so A1 ≈ 1.5× the REV1 Lévy training time.
≈ 3 h on one A40/4090, ≈ $2–3.

## Selftests (must pass before any data run)

- T1: `LevyTimeAttention` in self-attention mode with q_feat = k_feat equals the decode layer's
  forward on the same tensors (same code path; checks the wiring, not the maths).
- T2: on synthetic records, the first Lévy encoder layer of A1 satisfies the thinning identity to
  1e-6 with frozen keys and to the Monte-Carlo error with re-encoding of a context that has no
  upstream layer.
- T3: the propagated encoder read-outs Λ̄^{(ℓ)}_q use weights p_i that sum to one per query and
  per head, and reduce to Λ^{(ℓ)}_i when the decode intensity is a point mass on token i.
- T4: with all Lévy blocks replaced by cosine-softmax, A1's code path reproduces C1 bit-for-bit;
  with the encoder set to dot-softmax, it reproduces A0's REV1 forward on one stored batch.

## Deviations (append-only, dated)

- 2026-11-03 (runner written, before any data run). (1) The self term of an encoder query is
  tau*kappa(q_i, k_i), not tau*e^{sqrt d}: the layer uses separate q and k projections, so the
  cosine of a token with itself is not 1. Lambda_noself subtracts the actual per-head diagonal term
  (head-averaged). (2) T2 as declared asked for the frozen-key identity "to 1e-6"; an expectation
  cannot be checked to 1e-6 by sampling. The runner checks two things instead: the masked layer
  equals the subset sum tau*sum_{i in R} kappa_i to relative 1e-6 (the exact statement behind the
  identity), and E_R[Lambda^R_noself] = pi*Lambda_noself to 1% over 1000 draws. With the self term
  included the frozen-key ratio sits above 1 by (1-pi) tau kappa_ii / Lambda_i, since the query's
  own key is never thinned; both variants are reported. (3) The decode layer's per-token mass is
  kappa_i / sum_j kappa_j per head (the mollifier integrates to one), i.e. the cosine-softmax
  weight; T3c verifies this, and the same weights carry the encoder signals for the cosine control.
  (4) The re-encoded thinning check keeps at least one observation per record, as the REV1
  procedure does; the frozen-key check uses the same draws.
- Clarification recorded for the paper: rev1_lib.thinning_check (the rev5 Table 15 procedure)
  re-runs the whole model on the thinned context, so its "<1%" agreement is measured with the
  decode layer's keys RE-ENCODED, not frozen. K4 reports both.
