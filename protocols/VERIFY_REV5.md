# VERIFY_REV5: adversarial check of levy_attention_ts_rev5.tex

How it was checked: every number was recomputed with my own scripts from `rev2_out/*_rev2.json`, `rev2_out/procs_stats.json`, `rev2_out/SELFTEST_T5prime.json` and `rev1/results*/` (dilution). I also recomputed one HCP cell from the raw PhysioNet arrays (parameter-free sqrt(Dg), all 5 seeds). My HCP matched the JSON to 4 decimals in coverage_record and in width. Widths below are HCP, A->B, seed means. Line numbers refer to rev5.

## A. Issues, most serious first

1. **Abstract l.64 and contributions l.92: "best sparsification error of every estimator that does not fit … (0.40 and 0.26 … 0.46 and 0.31 for a five-model ensemble)".** IMPRECISE, and contradicted by the new Table 17. The claim holds for absolute-error AUSE only. On squared-error AUSE for PhysioNet, the ensemble scores 0.479 against 0.540 for Dg, and is better in 5/5 seeds. The post-hoc head (0.428) and the cosine-control Dg (0.431) are also better. **Fix:** write "best absolute-error sparsification error" in both places. Optionally add "on squared error it trails the ensemble on PhysioNet".

2. **Appendix "Squared error and the shape condition" (l.1278), and Response Point 2: "Dg (0.540) stays ahead of twenty-pass dropout (0.555)".** IMPRECISE. Dg is ahead in only 3/5 seeds, and the gap of 0.015 is well inside the std of 0.065/0.071. That makes it a tie. The paragraph also leaves out the rows that beat Dg on squared error on PhysioNet: ensemble 0.479 (5/5), post-hoc 0.428, cosine D 0.444, cosine Dg 0.431, and the fitted Eq. scale_dg 0.532. **Fix:** "level with twenty-pass dropout (0.555, ahead in three seeds) and behind the five-model ensemble (0.479, every seed)".

3. **"Dg is the best free ranker of absolute error on both datasets" (abstract l.63, intro l.86; §5.4 l.626 says "the best ranker on both datasets").** WRONG for PhysioNet as stated. By AUSE, σ_g is 0.389, the fitted Eq. scale_dg is 0.391, and Dg is 0.396. By Spearman the order is 0.303 / 0.307 / 0.302. The text even says next that "σ_g edges it to 0.389". The cosine-control Dg (0.355) is also free. **Fix:** "the projected read-outs (Dg, σ_g) are the best free rankers of absolute error on the Lévy model; Dg is best on USHCN and within 0.007 AUSE of σ_g on PhysioNet".

4. **l.624, unchanged paragraph "Both criteria on every row": "the median width of the split-conformal 90% interval, whose coverage is nominal by construction (tab:conformal)".** WRONG. This is stale and says what the reviewer objected to. **Fix:** "the record-level conformal 90% interval of Eq. conformal, whose coverage within a record is at least nominal in expectation (Prop. hcp; tab:conformal)". Also change "the conformal quantile" to "the record-weighted quantile".

5. **Width cost of record-weighting: "0 to 4% on PhysioNet and 2 to 7% on USHCN" (l.689, Response "Width cost", RESULTS).** IMPRECISE. Recomputed HCP/pooled seed-mean costs:
   - PhysioNet, unified-table Lévy free rows: σ̂ 0.1, U 0.6, K-draw 0.3, σ_g 0.8, trΣV 1.9, decomp 3.5, Dg 3.9 (%). That is 0–4%, OK. But the recommended sqrt(Dg) scale (Table 8/16) costs 4.8% A->B, and up to 7.5% in one seed.
   - USHCN: σ_g 2.4, decomp 3.1, sqrt Dg 3.1, Dg 3.7, K-draw 4.5, U 5.0, σ̂ 5.1, trΣV 5.4 (%). That is 2–5% in seed means. 7% appears only per seed (max 6.9%).

   **Fix:** "0 to 5% on PhysioNet and 2 to 5% on USHCN (seed means; up to 7% in single seeds)". (sqrt_trSigmaV on USHCN costs +31% A->B, but that row is not printed anywhere.)

6. **l.628: "Only the β-NLL head is narrower on PhysioNet (1.23, in four seeds of five)".** IMPRECISE. The cosine-control Dg (1.157), the cosine σ_g (1.164) and the dot-product Dg (1.199) are all narrower in mean than the Lévy Dg (1.265), and the text says so four sentences later. The β-NLL numbers are correct (1.229, 4/5). **Fix:** "Of the rows that change the model or fit on labels, only the β-NLL head is narrower …".

7. **Corollary 1 (l.478–482): logical gaps.**
   - (a) Assumption A1 conditions on "the query and its context". The corollary needs E[(y_i−μ_i)²|q_{1:n}] = c²Dg(q_i), which means y_i's conditional law must not change when we also condition on the other test inputs. A1 as written does not say this. **Fix:** add "and conditionally on all test inputs, each target satisfies A1", or state A1 jointly.
   - (b) The text says the corollary is what squared-error AUSE "speaks to". But `eval_uncertainty.ause` normalises the curves by the realised full-set mean error and subtracts the oracle. So the corollary orders the *expected unnormalised retained-MSE curve*, not E[AUSE]. With about 66k queries the effect is negligible, but the sentence "the quantity cor:mse speaks to" should say "up to the normalisation by the realised mean error".
   - The algebra itself is correct, and so is the argument that "dependence plays no role" (linearity).

8. **USHCN calibration size "only 83 records" (l.697), "83 calibration records" (l.828), "K_B = 83" (Response, RESULTS).** IMPRECISE. There are 167 validation records. `record_split` puts floor(167/2)=83 in A, so B has 84. The reported A->B direction therefore calibrates on 84 records, and B->A on 83. (`mk_rev2.py` sets K = int(167/2).) On PhysioNet B has 298 records. **Fix:** "83 or 84 records".

9. **Contributions l.92: "beating both by a fifth or more on the sparse one".** IMPRECISE. The ensemble margin is 19.6% (1.015 vs 0.816) and the post-hoc margin is 27.4%. **Fix:** "by 20 and 27%" or "by about a fifth or more". The abstract's "20% narrower" rounds correctly.

10. **Thinning, l.636: "control stays ahead … by 0.06 to 0.10 of width".** IMPRECISE. The seed-mean differences are 0.108, 0.093, 0.081 and 0.066, i.e. 0.07 to 0.11. The quoted range is only the difference of the rounded table entries. **Fix:** "0.07 to 0.11".

11. **T5′ (l.1276) and Response: "95.3 to 95.9% for nominal 95%".** The minimum is 0.95247, which rounds to 95.2. **Fix:** "95.2 to 95.9%". The other T5′ numbers are OK: 90.2–91.0, pooled 84.0 / 90.8, and every cell sits inside 1−α+2/(K+1).

12. **T5 (l.1276), unchanged: "the split-conformal wrapper of eq:conformal … covers within one point".** IMPRECISE and stale. Eq. conformal is now the record-weighted quantile, but T5 tested the earlier pooled wrapper. **Fix:** "(T5) the pooled split-conformal wrapper of the first revision …", or point to T5′.

13. **Lemma section heading l.1139 "\subsection{Rank dilution}" and l.1170 "\emph{Rank dilution.}".** Both are stale after the retitle to "Log-correlation dilution". In the lemma, "better linear ranker" should become "has higher log-Pearson correlation". At l.482, "this is why disagreement out-ranks σ̂" still reads as if the lemma explains the Spearman/AUSE ordering. Soften to "consistent with".

14. **Proposition 1 wording (l.432).**
    - "φ(Λ_q) is the mixture of 1/ν" is undefined at ν=0. Write "is E[1{ν≥1}/ν] under ν~Poisson(Λ_q)", which matches Eq. howto.
    - "a sampler whose number of draws is the (query's own) evidence" (l.86, l.486, l.822; abstract "draws as many values as the query has evidence") is loose. The count is Poisson with *mean* Λ_q. Write "whose expected number of draws".
    - Theory says "Full proofs are in app:proofs", but Prop 1 and Cor 1 have no appendix entry. Add a 2-line proof: on the grid, conditional multinomiality gives the law; iid categorical draws give tr Σ_V/ν.
    - The mathematics is correct, in the grid form the section states.

15. **l.1170: "after checking that the runner reproduces every stored pooled number exactly".** IMPRECISE. Coverage reproduces exactly. The decomp-row widths differ by ≤3.1e-7 (relative) and AUSE by ≤2.7e-5; this is DEVIATION-1, and the 66 mismatches are all of that kind. **Fix:** "exactly in coverage and to ≤3e-7 relative in width".

16. **Response Point 3: "Both had been narrower comparisons in the reviewed version".** Unclear wording. Write "the reviewed version reported Dg narrower than both in nine seeds of ten".

17. **Related work l.499: "Stochastic Attention … appeared shortly before our submission".** This needs checking. It is arXiv:2604.19530 (April 2026); confirm it predates the original TMLR submission date, otherwise say "concurrent". The title, authors and the "single global ν by dispersion matching" description agree with the arXiv page.

18. **Cosmetic:** `\begin{thebibliography}{49}`, but there are 51 \bibitem entries. This only matters for label width. `app:hcp` is defined but never referenced (harmless).

## B. Checked and OK (recomputed)

- **Abstract:**
  - Dg narrower than σ̂ by 8.3% and 25.4% (5/5 seeds both). Correct as "8 and 25%".
  - Tie with the ensemble on PhysioNet: 1.265 vs 1.266, 3/5 seeds.
  - 19.6% narrower than the ensemble on USHCN, 5/5 seeds.
  - Narrowest in mean among all Lévy-model rows on both datasets (PhysioNet next is σ_g 1.285; USHCN next is decomp 0.85).
- **§5.5 widths:**
  - σ̂ 1.38 / 1.09 (1.379, 1.095). Post-hoc 1.29 / 1.12 and ensemble 1.27 / 1.02, with Dg ahead 3/5 and 3/5 on PhysioNet and 5/5 and 5/5 on USHCN.
  - MC dropout beaten in 5/5 seeds on both datasets.
  - Cosine control 1.16 vs 1.26 (control narrower 5/5). Lévy 0.82 vs 0.91 on USHCN (5/5, 10.7%, so "11%" is OK).
  - "Nearly six times wider": cosine vdisp on USHCN, 7.63 vs the other seeds' mean of 1.32, ratio 5.8.
- **"Which scale":**
  - Parameter-free sqrt Dg 1.32 / 0.85 (1.321, 0.849). Affine Dg 1.26 / 0.82.
  - Interval score 2.239 vs 2.240 on PhysioNet (tie). 2.441 vs 2.537 on USHCN, correctly quoted as 2.44 vs 2.54.
- **Coverage:**
  - Unified-table rows: record coverage seed means 0.902–0.917.
  - Over σ̂/Dg/sqrt Dg × 3 levels × {AB, BA, pf}, excess over nominal is −0.002 to +0.69 pts on PhysioNet and +0.92 to +1.62 on USHCN. The worst single seed is −0.94 pt, so "no seed more than one point short" holds.
  - Pooled quantile: PhysioNet record coverage 89.55 / 89.49 (correct as "89.5%"); USHCN worst seed −1.57 (correct as "1.6").
  - Double use vs pooled: seed-mean |Δ| ≤ 0.15 pt (correct as "<0.2"). Pooling moved record coverage by up to 1.04 pt in seed means (correct as "up to one point").
  - Record size vs mean score, Spearman on calibration half B: −0.344 (5 seeds; −0.31 to −0.39). Correct as "−0.35".
- **Thinning:** USHCN width edge 5+5+4+5 = 19/20 cells. PhysioNet Lévy narrower in 0/20 cells.
- **Lemma:** |pred−meas| ≤ 8.8e-8 in all 40 cells. Spearman agreement 35/40, i.e. 25/30 printed plus dot-product 10/10.
- **Squared-error AUSE (Table 17):** every printed value matches the JSONs.
  - USHCN: Dg 0.450 = fitted, ensemble 0.452. Dg is the best Lévy free signal.
  - PhysioNet: trΣV 0.443 and σ_g 0.488 are better than Dg 0.540.
- **Table 18 location–scale values:** match. κ is 0.59–0.65 in PhysioNet deciles 2–10 and 0.42 in decile 1; USHCN κ is 0.23–0.72.
- **Shift numbers quoted in the new text:** dispersion-alone 8.10 vs plain ACI 5.33; 1/Λ 1.18; σ̂ 0.18 (Table 13).
- **Shape condition (§3.1 (i)):** correct. If (y−μ)/(c√Dg) has a law independent of q, then |y−μ| is a scale family in √Dg, so it is stochastically increasing and Dg orders the mean and every quantile. A1 does not imply this. The decile κ/q90 check is a necessary-condition check, which is how the text uses it.
- **Proposition 4 proof:** correct.
  - Replacing F_{K+1} by a point mass at +∞ lowers the mixture CDF pointwise, so Q* ≤ Q_α, and hence P(R>Q_α) ≤ P(R>Q*). The direction is right.
  - Q* is symmetric in the records, and the J_k are uniform and independent. Record exchangeability then gives P(R_{K+1,J}>Q*) = E[1−G(Q*)] ≤ α by right-continuity.
  - It reduces to split conformal at N_k=1, which matches the code's unit check. The `hcp_q` implementation equals Eq. conformal.
  - Lee et al.'s upper bound 1−α+2/(K+1) (Thm 1, distinct scores across groups, hierarchical exchangeability) is quoted correctly in our K notation.
  - Remaining assumption, stated but worth keeping explicit: validation and test records must be exchangeable given the training set and half A. This needs a random record-level val/test assignment.
- **Phrases the reviewer objected to:**
  - "not the variance of any sampler": gone.
  - "exact rather than heuristic": gone.
  - "correct/right ranker of |y−μ|": gone. The remaining "right *ranker*" text is in the regime paragraph, now "the ranker Prop. decomp derives for squared error".
  - Lemma-as-Spearman: removed from the lemma text and Table 14, apart from the stale items in A13.
  - Finite-sample pooled coverage: gone, apart from l.624 (A4) and T5 (A12).
- **References and numbering:**
  - Every \cref/\ref in rev5 and the input tables resolves; no duplicate labels; all cites have bibitems.
  - Response numbering matches the source order: Tables 4, 5, 7, 8, 13, 14, 16, 17, 18; App A.5 = Prop 4; A.6 = lemma; Eq. conformal is still equation 21.
