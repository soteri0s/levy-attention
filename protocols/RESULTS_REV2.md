# RESULTS_REV2 — rescoring for the second TMLR review (executed 2026-10-08)

Protocol: `DECLARED_REV2.md` (written before any computation). Runner: `score_rev2.py` (+ `libload.py`),
tables: `mk_rev2.py`, claim checks: `claims_rev2.py`. Inputs: the stored REV1/REV1b/REV1c arrays only.
No training, no forward pass, no RunPod. Wall time ≈ 50 min on 2 CPU cores.

## R2-5 selftest T5′ — PASS (run first)
2,000 replications per cell, record-averaged coverage of a uniformly drawn target of a new record.

| scenario | K | α | HCP | pooled | one per record |
|---|---|---|---|---|---|
| S1 record effect | 80 | 0.10 | 0.9090 | 0.8981 | 0.9018 |
| S1 | 80 | 0.05 | 0.9589 | 0.9468 | 0.9505 |
| S1 | 300 | 0.10 | 0.9023 | 0.8993 | 0.9004 |
| S1 | 300 | 0.05 | 0.9525 | 0.9491 | 0.9503 |
| S2 large records easy | 80 | 0.10 | 0.9100 | **0.8399** | 0.9019 |
| S2 | 80 | 0.05 | 0.9587 | **0.9078** | 0.9506 |
| S2 | 300 | 0.10 | 0.9025 | **0.8413** | 0.9005 |
| S2 | 300 | 0.05 | 0.9526 | **0.9098** | 0.9506 |

HCP inside [1−α−3se, 1−α+2/(K+1)+3se] in every cell; HCP = split conformal at N_k = 1 (unit check).
The pooled quantile fails in S2 as expected: this is the defect the reviewer named.

## R2-0 reproduction — met, with one tolerance deviation
Every pooled conformal coverage of every row (1,070 cards, 50 run files) reproduces the stored JSON
exactly. DEVIATION-1 (declared here, after the fact): the 1e-9 tolerance was too strict for two things
that involve floating-point order, not for the conformal step itself — (a) median widths of the
`decomp[·,U]` rows, whose Nelder–Mead fit differs by ≤3.1e-7 relative between the pod and this CPU;
(b) AUSE recomputed from float32 arrays, ≤2.7e-5 absolute (tie order). Neither is visible at the
printed precision. No row was excluded.

## R2-1 record-level conformal (all rows)
90% level, split A→B, five seeds, mean. Coverage = record-averaged (the guaranteed quantity).

| | pooled cov / rec / width | HCP cov / rec / width |
|---|---|---|
| PhysioNet σ̂ | .904 / .906 / 1.378 | .904 / .907 / 1.379 |
| PhysioNet Dg (affine) | .901 / **.896** / 1.218 | .909 / .904 / 1.265 |
| PhysioNet √Dg (affine) | .901 / **.895** / 1.283 | .910 / .905 / 1.344 |
| USHCN σ̂ | .902 / .904 / 1.042 | .911 / .913 / 1.095 |
| USHCN Dg (affine) | .903 / .902 / 0.787 | .913 / .913 / 0.816 |
| USHCN √Dg (affine) | .906 / .906 / 0.843 | .916 / .916 / 0.869 |

- The pooled quantile left the record-averaged coverage of the projected scales on PhysioNet half a
  point below nominal (min seed 0.890): records with more targets have smaller scores (Spearman −0.35
  between record size and mean |e|/√Dg, five seeds). HCP restores it at +4% width.
- On USHCN (K_B = 83 or 84) HCP over-covers by ~1–1.6 points: the 1/(K+1) mass at infinity. Width +2–5% in seed means (up to 7% in single seeds).
- Across the three Lévy scales × 3 levels × {A→B, B→A, parameter-free}: seed-mean record coverage
  exceeds nominal by 0.0–0.7 pt (PhysioNet) and 0.9–1.6 pt (USHCN); worst single seed −0.94 pt.
- Every unified-table row: record coverage seed means 0.902–0.917; widths up 0–5% (PhysioNet, incl. √Dg) and 2–5%
  (USHCN) for Lévy free signals, seed means; cosine-control head-mean rows on USHCN up 14–20% (unstable seed).

Claims affected (all rewritten in rev5):
- Dg vs σ̂: 8% (PhysioNet) and 25% (USHCN) narrower, every seed (was "12 to 24%").
- Dg vs ensemble: PhysioNet 1.265 vs 1.266 (3/5 seeds) — a TIE (was "narrower"); USHCN 20% narrower, 5/5.
- Dg vs post-hoc head: PhysioNet 1.265 vs 1.288 (3/5) — tie; USHCN 27% narrower, 5/5.
- β-NLL head narrower on PhysioNet (1.229, 4/5 seeds) at +7.8% MAE (was "ties").
- Cosine control Dg vs Lévy Dg: PhysioNet 1.16 vs 1.26 (control 5/5); USHCN Lévy 0.82 vs 0.91 (5/5), 11%.
- Thinning sweep, USHCN width edge: 19 of 20 seed–rate cells (was 20/20); ρ=0.5 now 4/5.
- Declared rule on "narrowest valid intervals of any estimator that keeps the model's accuracy":
  the Dg row is still narrowest in mean among Lévy-model rows on both datasets, but the margin over the
  ensemble on PhysioNet is 0.1%, so the sentence was rewritten to "narrowest of any estimator on the
  trained model, tied with a five-model ensemble on the dense dataset and 20% narrower on the sparse one".

## R2-2 squared-error AUSE — a real negative on PhysioNet
| | PhysioNet |e| / e² | USHCN |e| / e² |
|---|---|---|
| Lévy Dg | 0.396 / 0.540 | 0.256 / 0.450 |
| Lévy trΣV | 0.437 / **0.443** | 0.341 / 0.502 |
| Lévy σg | 0.389 / 0.488 | 0.268 / 0.473 |
| Lévy σ̂ | 0.537 / 0.572 | 0.404 / 0.583 |
| MC dropout | 0.484 / 0.555 | 0.560 / 0.746 |
| ensemble | 0.460 / 0.479 | 0.313 / 0.452 |
USHCN: Dg is the best Lévy free signal on squared error too, as Corollary 1 predicts.
PhysioNet: it is not — trΣV, σg, the ensemble (0.479, 5/5) and the post-hoc head (0.428) rank squared error better; Dg is level with MC dropout (3/5). Reported in the paper (§5.4 one sentence,
App. tests paragraph, Limitations), not hidden.

## R2-3 location–scale diagnostic
PhysioNet Lévy Dg: κ = 0.59–0.65 across deciles 2–10 (approximately constant, heavy-tailed), decile 1 κ = 0.42
(rare large errors at the lowest Dg — the same decile that sat above the second in the REV1 reliability
check). USHCN: κ = 0.23–0.72, shape changes with Dg; the condition fails. Explains R2-2.

## R2-4 Lemma 1 split
log-Pearson identity holds to <1e-7 in all 40 cells (so its sign is right 40/40 for log-Pearson);
Spearman ordering agrees 35/40 (empirical). Table relabelled accordingly.

## Reproduce
From `revision/`: extract `rev1/rev1_package.tar.gz` into `pkg/`, then
`python3 rev1/score_rev2.py --selftest && python3 rev1/score_rev2.py --run` (writes `rev2_out/`),
`python3 rev1/mk_rev2.py` (tables), `python3 rev1/claims_rev2.py` (numbers quoted in the text).
Scripts expect to run with `revision/` as working directory (paths `rev1/…`, `pkg/rev1`, `rev2_out/`);
`mk_rev2.py` and `claims_rev2.py` carry the absolute path of the build machine in `H` — edit it.
Outputs archived in `rev1/rev2_out.tgz`.

## Adversarial verification
A separate verifier recomputed every changed number (VERIFY_REV5.md). Its 18 findings were applied in rev5: absolute-error qualifiers in abstract/intro, "projected read-outs" (σg 0.389, fitted 0.391, Dg 0.396 on PhysioNet) instead of "Dg" as best absolute-error ranker, a stale "nominal by construction" sentence in §5.4, width-cost ranges, 83/84 records, 0.07–0.11 thinning gap, 95.2, T5 wording, lemma headings, φ as E[1{ν≥1}/ν], "expected number of draws", joint conditioning in Corollary 1, appendix proofs of Proposition 1 and Corollary 1.
