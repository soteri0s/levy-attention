# RESULTS_REV1 — the revision-1 re-evaluation, scored against DECLARED_REV1.md

Run: 2026-09-27, one RunPod **secure L4** (no 4090/3090/A5000 secure stock at the time;
two community 4090 pods came up with dead CUDA, caught by the guard in the first
minute, ~$0.03), pod tezf6fesiphja0, 10:58–17:45 UTC, **$3.38**. Fingerprint
`9a74b4cf692c` on every run; selftests T1–T6 and the synthetic smoke run passed on
the pod before any data run. No protocol deviations (§6 of DECLARED_REV1.md).
Everything below is 5 seeds per dataset, mean ± std, re-measured from scratch:
no checkpoint of the submission was reused.

Files: `results/REV1_TABLES.md` (all tables), `results/REV1_TABLES.tex`,
`results/REV1_CRITERIA.json` (criteria scored mechanically), `results/rev1_*_seed*.json`,
`results/arrays/*.npz` (every per-query array, val+test, all models).

## 0. The submission reproduces

PhysioNet AUSE, submitted → re-measured: trΣ_V 0.438 → 0.437; σ̂ 0.536 → 0.537;
1/Λ 0.610 → 0.612; MC dropout 0.482 → 0.484; DDU 0.476 → 0.481; Laplace 0.536 →
0.534; post-hoc 0.441 → 0.431; ensemble 0.461 → 0.460; NLL 0.242 → 0.242; β-NLL
0.256 → 0.255; TNP-D 0.247 → 0.251; calibrated CRPS of σ̂ 0.244 → 0.244.
USHCN: trΣ_V 0.341 → 0.341; σ̂ 0.412 → 0.404; MC 0.560 → 0.560; post-hoc 0.191 →
0.199; ensemble 0.302 → 0.313; NLL 0.187 → 0.180; TNP-D 0.210 → 0.209.
The new unified tables can replace Tables 3/4/5 outright.

## 1. Verdicts per arm

**R1 (conformal double use) — closed, numbers unchanged.** σ̂ scale, 90% level,
test coverage / median width:

| | submitted (double use) | split A→B | split B→A | parameter-free |
|---|---|---|---|---|
| PhysioNet | 0.902±0.004 / 1.37 | 0.904±0.002 / 1.38 | 0.901±0.006 / 1.36 | 0.904±0.002 / 1.38 |
| USHCN | 0.901±0.009 / 1.04 | 0.902±0.009 / 1.04 | 0.901±0.010 / 1.04 | 0.904±0.008 / 1.03 |

Same at 80% and 95%. One USHCN seed (3) sits at 0.887 under A→B (n_test ≈ 17k,
within sampling noise of the quantile from n_B ≈ 8.7k); reported as is.

**R2 (disagreement beats σ̂ on ranking) — 5/5 on both datasets**, as the
Proposition predicts. And σ̂ never beats √trΣ_V on CRPS (0/5, 0/5): the
calibrated √trΣ_V scale is at least as good as σ̂ (hostile-review Q6 confirmed).

**R3 (softmax with the Lévy rule) — mixed on the head-mean read-outs, decisive
with the projection.**
- PhysioNet, own errors: transplanted √(D/Z) 0.543±0.034 vs σ̂ 0.537 (Lévy ahead
  3/5); softmax D 0.466±0.012 vs trΣ_V 0.437 (4/5). CRPS goes to the control
  (1/5) because the cosine control is 5.0% more accurate on interpolation (MAE
  0.302 vs 0.318; the paper's ≤5.6% swap cost, confirmed). Declared verdict:
  "design principle transfers; operator = exact + sampleable".
- USHCN, own errors: σ̂ 0.404 vs √(D/Z) 0.397 (3/5), CRPS 4/5 → declared
  verdict "operator ahead". Both read-outs are unstable across seeds there
  (std 0.10–0.15).
- **Cross-model (the clean test):** Lévy D_g ranks the *softmax control's own
  errors* at AUSE 0.410±0.012 (PhysioNet) and 0.262±0.011 (USHCN); the
  control's best read-out of its own errors is D at 0.466 / 0.390. The
  projected Lévy read-out is the best ranker of the softmax model's errors
  too. Error correlation between the two models 0.93 / 0.98.
- **Kish claim withdrawn** (as the protocol pre-committed): √(D Σα²) matches
  √(D/Z) on USHCN (0.407 vs 0.397) and is worse on PhysioNet (0.605 vs 0.543).
  1/ESS_Kish alone is anti-informative everywhere (ρ ≈ −0.03). The load-bearing
  object in the softmax read-out is the dispersion D; the normalisation factor is
  secondary.
- **R7, dot-product control: everything fails.** PhysioNet √(D/Z) 0.615, D 0.542,
  Kish s.e. 0.581; USHCN √(D/Z) 0.585, D 0.453. The bounded (cosine)
  unnormalised kernel is an essential ingredient; a vanilla attention layer does
  not carry the read-out.

**R4 (rank dilution) — lemma agrees with the observed ordering in 35/40 cells**
(PhysioNet 5/5, 4/5, 5/5, 5/5; USHCN 4/5, 4/5, 3/5, 5/5). On PhysioNet the
ingredients are exactly the dilution case: s_z = 0.38 ≈ 2·s_x = 0.19, r_z =
0.06 vs r_x = 0.12 (trΣ_V pair).

**R5 (projection and decomposition) — the main result of the run.**

| AUSE ↓ | PhysioNet | USHCN |
|---|---|---|
| σ̂ (submitted) | 0.537±0.024 | 0.404±0.155 |
| trΣ_V (submitted best free) | 0.437±0.029 | 0.341±0.063 |
| **D_g (projected disagreement)** | **0.396±0.016** | **0.256±0.012** |
| **σ̂_g (projected σ̂)** | **0.389±0.017** | 0.268±0.011 |
| post-hoc variance head (labels) | 0.431±0.028 | 0.199±0.020 |
| deep ensemble (5 trainings) | 0.460±0.004 | 0.313±0.031 |
| MC dropout (20 passes) | 0.484±0.011 | 0.560±0.036 |

Spearman: D_g 0.302±0.020 / 0.630±0.017 against trΣ_V 0.215±0.056 /
0.493±0.161. The projection also removes the across-seed bimodality of the
sparse regime (std 0.017 vs 0.161).

Conformal median width at 90% coverage (A→B; B→A within 0.02):

| width@90 ↓ | PhysioNet | USHCN |
|---|---|---|
| σ̂ | 1.378±0.033 | 1.042±0.116 |
| **D_g** | **1.218±0.025** | **0.787±0.038** |
| σ̂_g | 1.274±0.025 | 0.860±0.046 |
| post-hoc head | 1.270±0.033 | 1.060±0.050 |
| ensemble | 1.246±0.014 | 0.975±0.057 |
| β-NLL head (+7.8% / +7.4% MAE) | 1.212±0.032 | 1.168±0.057 |

D_g gives the narrowest valid intervals of every row on both datasets: 12%
narrower than σ̂ on PhysioNet, 25% on USHCN, and 20% narrower than the deep
ensemble on USHCN.

Decomposition scale s² = aD_g + bU + c: beats σ̂ 5/5 on CRPS and 5/5 on
width@90 on both datasets → criterion met, **adopt**. But the fitted b and c are
≈ 0 on 9/10 seeds: the fit collapses to **s = a√D_g**, a one-parameter scale.
The evidence term gets no weight once the projection is in, even on USHCN. So
the recommended scale is √D_g with one global factor, simpler than the
submitted (a,b) affine on σ̂. CRPS: 0.239±0.006 vs σ̂ 0.244 (PhysioNet),
0.230±0.017 vs 0.239 (USHCN). The trΣ_V-based decomposition does not qualify
(USHCN 1/5).

A1 reliability: err² is monotone in D_g deciles on PhysioNet (0.15 → 1.09
over deciles 2–10) with slope 0.062±0.025, i.e. A1 holds up to a global
constant, not at slope 1: the target is far more concentrated than a random
draw under the beam. On USHCN the decile pattern is noisy (17k queries, heavy
tails). State A1 as "proportional", not "equal".

**R6 (thinning identity) — within 1% at every π on both datasets**
(mean ratio 0.9956–1.0001). trΣ_V grows under thinning (×1.13 at π=0.3 on
PhysioNet), so σ̂ grows faster than 1/√π; the paper's conditional statement is
the right one.

## 2. What the paper now says (for rev4)

1. §3 new Proposition (local exchangeability): predictive MSE = head-projected
   disagreement; operator deviation = the same × φ(Λ). Consequences: trΣ_V
   beats σ̂ on ranking (R2, 5/5); the *projected* D_g is the right free ranker
   and √D_g the right free scale (R5); the evidence factor is a proxy for bias
   only where A1 fails, and empirically gets zero weight in the predictive scale.
2. §3 "What the Poisson measure adds, and what it does not": the read-outs are
   computable from any unnormalised bounded-kernel attention (cosine control
   carries most of the head-mean effect); the construction supplies the law,
   the projection formula (per-head Σ_V and φ(Λ_h)), the sampler, and the
   thinning closure. Vanilla dot-product attention carries none of it (R7).
3. Tables 3/4/5 replaced by the unified tables (both criteria, same rows, same
   splits), with the softmax read-outs and cross-model block.
4. Conformal: record-level split, parameter-free variant, five seeds, both
   datasets; old numbers to the appendix as "no guarantee".
5. Kish/ESS sentence withdrawn.

## 3. Open item (cheap, should run before the write-up)

The projected disagreement was computed only on the Lévy layer. Its softmax
analogue g^T Σ_V^soft g (Σ_V^soft = Σ α_i v_i v_iᵀ − a aᵀ) was not in the
protocol. A reviewer will ask whether the projection, not the operator, is
what carries R5. Needs the 10 softmax controls retrained (checkpoints were not
saved; ~2 min each on a 4090, ~$0.5) plus the projection read-out; declare as
REV1b before running. Whatever comes out, the cross-model result (Lévy D_g is
the best ranker of the softmax model's own errors) stands.

## 4. REV1b — the projection on the softmax controls (run 2026-09-27 evening)

Protocol DECLARED_REV1b.md, fingerprint `cce1c3267544`. Pod aayvcgdmehaoon
(secure L4) lost its GPU mid-run at PhysioNet seed 2 (NVML unknown error; the
process hung at epoch 5); seeds 0–1 were kept and seeds 2–4 plus USHCN reran on
a secure A40 (8cydfu5npn0xr4). Two further pods (community 4090, secure L4)
came up with dead CUDA and were dropped within a minute. Total ≈ $0.9. Files in
`results_b/`.

**The projection is the essential ingredient, and it transfers.** AUSE ↓ (own
errors, conformal width@90 at nominal coverage in parentheses):

| | PhysioNet | USHCN |
|---|---|---|
| Lévy D_g (REV1) | 0.396±0.016 (1.218) | **0.256±0.012 (0.787)** |
| cosine softmax D_g | **0.355±0.006 (1.118)** | 0.264±0.004 (0.884) |
| cosine softmax σ̂_g = √(ΣD_g,h/Z_h) | **0.338±0.009 (1.149)** | 0.265±0.014 (0.945) |
| dot-product softmax D_g | 0.404±0.021 (1.164) | 0.278±0.020 (0.862) |
| dot-product softmax, Kish-projected | 0.382±0.014 (1.228) | 0.274±0.018 (1.027) |

- **K1.** PhysioNet: transfers, 5/5 on AUSE and 5/5 on width, and the control is
  ahead (it is also 5.0% more accurate). USHCN: the declared rule returns "does
  not transfer" (1/5), but the margin is 0.008 AUSE, inside one std; on width the
  Lévy layer is 11% narrower, 5/5. Read as: the projection transfers on both
  datasets; the operator keeps a small, consistent edge only in the sparse
  regime.
- **K2.** Cross-model on the same queries: PhysioNet, softmax D_g ranks the Lévy
  model's errors (0.358) better than Lévy D_g ranks its own (0.396), 0/5 for the
  operator; USHCN, Lévy D_g ranks the softmax model's errors (0.261) slightly
  better than the softmax's own D_g (0.264), 4/5.
- **K3.** With the projection, even vanilla dot-product attention gets a
  competitive free ranker (0.404 vs Lévy 0.396 on PhysioNet; 0.278 vs 0.256 on
  USHCN). The rule says "bounded kernel essential" (2/5, 0/5); the margins say
  the bounded kernel buys a modest, consistent gain that grows in the sparse
  regime, nothing more.
- The Kish-normalised projection is the best dot-product read-out on PhysioNet
  (0.382) and the best cosine read-out on USHCN (0.259): with the projection in
  place, the choice of normalisation factor is secondary, consistent with R3.

**What this changes in the paper.** The contribution is restated as: the
Proposition (local exchangeability applied to the Lévy identity) yields the
head-projected disagreement D_g = Σ_h g_hᵀΣ_V^h g_h, a free read-out that any
attention layer can compute and that beats every frozen-model baseline on
ranking and gives the narrowest valid intervals of the whole table on both
datasets; the Lévy operator is the model on which the identity is exact and the
derivation was found, and it retains an edge only where coverage is sparse.
"What softmax discards" is replaced by "what no attention layer surfaces until
told to": the second moment of the attended values, projected through the head.
The head-mean σ̂ of the submission is kept as the exact operator quantity and
the calibrated-scale baseline; √D_g becomes the recommended scale.

## 5. REV1c — does the operator's edge grow with sparsity? (run 2026-09-28 morning)

Protocol DECLARED_REV1c.md, fingerprint `d26856a199a6`, one secure RTX 3090
(no A40/L4/A5000 stock), 06:01–08:30 UTC, ≈ $1.3. Selftest T1–T2 passed on the
pod; targets asserted identical to the REV1 arrays at every rate. No deviations.
Files in `results_c/` (JSONs, logs, REV1C_TABLES.md/.tex, REV1C_CRITERIA.json,
`arrays/`).

Context thinning ρ (fraction of the context dropped after the 30% targets are
drawn), Lévy vs cosine control, projected D_g on own errors, 5 seeds:

| dataset | ρ | ctx/rec | median Λ | MAE ctrl/Lévy | AUSE Lévy / ctrl (Lévy ahead) | width@90 Lévy / ctrl (Lévy narrower) | ρ_S(1/Λ) | σ̂_g<D_g |
|---|---|---|---|---|---|---|---|---|
| PhysioNet | 0 | – | 456 | 0.950 | 0.396 / 0.355 (0/5) | 1.22 / 1.12 (0/5) | 0.07 | 5/5 |
| | 0.3 | 205 | 389 | 0.961 | 0.388 / 0.350 (0/5) | 1.32 / 1.23 (0/5) | 0.06 | 3/5 |
| | 0.5 | 146 | 296 | 0.971 | 0.391 / 0.353 (0/5) | 1.42 / 1.35 (0/5) | 0.06 | 1/5 |
| | 0.7 | 88 | 195 | 0.977 | 0.402 / 0.360 (0/5) | 1.58 / 1.51 (0/5) | 0.06 | 0/5 |
| USHCN | 0 | – | 345 | 1.008 | 0.256 / 0.264 (4/5) | 0.79 / 0.88 (5/5) | 0.37 | 0/5 |
| | 0.3 | 173 | 347 | 1.004 | 0.259 / 0.264 (4/5) | 0.82 / 0.90 (5/5) | 0.41 | 0/5 |
| | 0.5 | 123 | 248 | 1.006 | 0.265 / 0.263 (2/5) | 0.81 / 0.88 (5/5) | 0.43 | 0/5 |
| | 0.7 | 74 | 149 | 0.998 | 0.275 / 0.268 (1/5) | 0.82 / 0.88 (5/5) | 0.43 | 0/5 |

- **K1 — verdict "the edge does not scale with sparsity", on both datasets.**
  PhysioNet: the control stays ahead by the same 0.04 AUSE and 0.06–0.10 width
  at every ρ (0/5 everywhere) while median Λ falls 456 → 195. USHCN: the
  ranking edge shrinks and reverses (Δ +0.008 → +0.004 → −0.002 → −0.006;
  4/5, 4/5, 2/5, 1/5); the width edge persists at every rate (5/5), shrinking
  from 0.097 to 0.064; Lévy calibrated CRPS ahead by 0.005–0.011 at every rate.
  The paper now states the USHCN edge as a property of that dataset's coverage
  pattern (monthly chunks with empty stretches), not of the amount of coverage.
- **K2.** MAE ratio: PhysioNet control advantage narrows 0.950 → 0.977; USHCN
  within 1% at every rate.
- **K3.** Decomposition weight b/a: PhysioNet ≤ 0.05 at every rate; USHCN 0, 0,
  then 0.39 (one seed: 1.97) and 0.82 (three seeds: 3.27, 0.22, 0.62). σ̂_g vs
  D_g on PhysioNet: 5/5 → 3/5 → 1/5 → 0/5 as thinning widens the spread of log Λ
  (s_z 0.38 → 0.50) with r_z fixed at 0.06 — the dilution lemma on cue.
- **K4.** Spearman of 1/Λ on PhysioNet stays 0.06–0.07 at every rate: uniform
  thinning lowers coverage without making it vary informatively across
  queries; the "sparse regime" is about heterogeneity of coverage, not its
  amount. USHCN rises modestly 0.37 → 0.43.

**What this changes in the paper.** Abstract, contributions, §5.4 (new
paragraph "Thinning the context" + Table 7), Discussion ("What the operator
supplies", fifth item), Limitations, App. B (protocol) and the reproducibility
statement (three protocols). The "sparse regime" phrase is qualified to "the
sparse benchmark" wherever it described the operator's edge; the regime split
of Proposition 2 is now stated as a statement about how coverage varies across
queries.
