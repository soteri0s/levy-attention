# DECLARED_REV2 — rescoring for the second TMLR review (written 2026-10-08, before any computation)

Scope: zero-cost rescoring of the stored REV1 / REV1b / REV1c per-query arrays (`results*/arrays/*.npz`).
No model is trained, no checkpoint is loaded, no forward pass is run. Every model, split (stored `split_A`),
signal and fitted scale is the one already reported; only the calibration step of the conformal wrapper
and three descriptive diagnostics change.

## R2-0 Reproduction check (precondition)
For every run file and every row that carries `conformal_AB` / `conformal_BA`, the runner recomputes the
existing pooled split-conformal block from the arrays. Coverage and median width must equal the stored JSON
to 1e-9. Any mismatch stops the run and is reported; nothing below is computed on a non-reproducing row.

## R2-1 Hierarchical split conformal (reviewer 2, point 3)
Calibration half Q (B in A→B, A in B→A) holds K records, record k holding N_k targets with scores R_ki.
- HCP (Lee, Barber & Willett 2023): T_α = Q_{1−α} of the measure Σ_k Σ_i δ_{R_ki}/((K+1)N_k) + δ_{+∞}/(K+1).
- Subsample-once (Dunn, Wasserman & Ramdas 2023): one uniformly drawn target per record, standard split
  conformal with n = K; 200 independent draws, mean and sd of test coverage/width reported.
- Pooled (the REV1 procedure) kept as the reference row, labelled "no finite-sample guarantee".
Test estimands, for every procedure: (a) record-averaged coverage = mean over test records of the in-record
coverage (the quantity the HCP / subsample guarantee concerns); (b) target-pooled coverage (as before);
median and mean width and interval score over test targets, as before.
Levels α ∈ {0.2, 0.1, 0.05}; both orders; fitted (affine CRPS on the fit half, unchanged) and parameter-free.
Rows: every row of tab_conformal, tab_unified_phys, tab_unified_ushcn (REV1 + REV1b), tab_sparsity (REV1c).
Test records are identified by `levy_test/rid` (REV1, REV1c) or `<kind>_test/rid` (REV1b); streams without
their own rid are asserted target-identical (y equality) to the Lévy stream before its rid is used.

Declared reading: every conformal number in the paper is replaced by the HCP number. The sentence
"narrowest valid intervals of any estimator that keeps the model's accuracy" is kept only if the Dg row is
still the narrowest accuracy-keeping row at 90% under HCP on both datasets; otherwise it is rewritten to what
HCP shows. The coverage statement is rewritten to the record-averaged HCP coverage, whatever it is.

## R2-2 Squared-error sparsification (reviewer 2, point 2)
For every row of the unified tables: AUSE computed by the same `ause` function with e² in place of |e|
(sparsification of the retained mean squared error, the metric Proposition 2 speaks to). Spearman is not
recomputed (identical for |e| and e²). Reported in an appendix table whatever the ordering.

## R2-3 Location–scale diagnostic for Dg (reviewer 2, point 2), descriptive
Test queries of the Lévy model binned into deciles of Dg. Per decile, with e = y − μ and z = e / RMS_bin(e):
κ = mean|z| (= √(2/π) ≈ 0.80 for a Gaussian), and q90 = 0.9-quantile of |z|. Under the location–scale
condition both are constant across deciles. Reported: per-decile values (seed means), and max/min across
deciles 2–10. No threshold; no claim beyond "approximately constant" / "not constant" as the numbers show.
Same for the cosine control's Dg.

## R2-4 Lemma 1 table split (reviewer 2, point 2)
From the stored dilution JSON: the log-Pearson ordering (exact consequence of the identity) and the Spearman
ordering are counted separately. No recomputation.

## R2-5 Selftest T5′ (before any real-data scoring)
Synthetic hierarchical data, 2000 replications per scenario, K ∈ {80, 300}, α ∈ {0.1, 0.05}:
(S1) exchangeable targets with a strong record random effect; (S2) record size negatively correlated with the
record's error scale (large records easy). Pass condition for the implementation: HCP record-averaged
coverage ∈ [1−α − 3·MCse, 1−α + 2/(K+1) + 3·MCse] in every cell. Pooled coverage is reported; it is expected
to fall below 1−α in S2 (record-averaged), which demonstrates the defect the reviewer names. If it does not,
that is reported and does not affect R2-1.
