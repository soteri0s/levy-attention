# RESULTS_SOFTSCALE — the softmax-analog σ̂ test
### (protocol: DECLARED_SOFTSCALE.md, declared 2026-08-23 before this run)

Run: 2026-08-23, one RunPod RTX 4090 (SECURE, $0.74/h), pod qr3qy1l33w42e6,
total wall ~30 min ≈ **$0.40**. Fingerprint e38a30d8f6fd. Selftest (4 parts,
signal path / harness / matched packs / e2e smoke): PASSED locally and on the
pod before anything ran. No deviations from the protocol.

## 1. What ran

Five softmax controls `soft_s0..4.pt` trained with the verbatim matched recipe
(torch seeds 100–104, data split seed 0, 60 epochs — 1.7–1.8 min each; best
val MSE 0.297–0.305, vs the levy trunks' recorded range). Streams C0/C1/C2/C4
× seeds 0–4, both models forwarded on byte-identical packs (hash recorded per
run), each side scored against its own fixed-score frontier.

**Predictive parity**: soft/levy val MAE ratio **0.961** (softmax slightly
better; guard ≤ 1.10 satisfied — trivially, in the direction that makes the
result stronger).

## 2. Result: **K-GENERAL** — the pre-registered kill fired on 3/3 shifted streams

Frontier ratios (excess coverage debt / frontier debt at own width; < 1 beats
the frontier; 5-seed mean [median] and per-seed values):

| stream | levy BP_sigma_PID | soft BP_sigma_PID (σ̂_soft + PID) |
|---|---|---|
| C1 | 0.019 [0.000] — .004/.000/.000/.000/.089 | **0.034 [0.000]** — .167/.000/.000/.000/.000 |
| C2 | 0.022 [0.000] — .000/.000/.108/.000/.000 | **0.049 [0.026]** — .083/.000/.136/.026/.000 |
| C4 | 0.047 [0.000] — .086/.000/.000/.000/.150 | **0.088 [0.072]** — .230/.000/.000/.072/.138 |

The softmax analog σ̂_soft = √(vdisp / Λ_soft), read for free from a
softmax-trained trunk's attention weights, **reproduces the hardening result
seed for seed**: it beats its own width-matched frontier on essentially every
seed of every shifted stream, with ratios of the same order as the Lévy arm
(1.5–2× the Lévy ratios, far inside the declared 1.5×-or-≤1.0 K-GENERAL
band, nowhere near the 3× K-LEVY band). On C0 (no shift) both sides pay no
width tax (levy BP width 1.403 vs F(0.10) 1.400; soft 1.379 vs 1.360).

Criterion count: K-GENERAL 3/3 shifted streams (needed 2), K-LEVY 0/3,
REGRESSION 0/3 (BP_sigma_PID re-confirmed in this harness: the CONF3 result
stands).

## 3. What still separates the operators — the form, not the operator

The two softmax rival scales run alongside pin down *what* carries the effect:

- **S_ent (entropy scale): catastrophic failure.** Unscorable everywhere,
  excess debt 24–50 (vs < 1 for σ̂_soft), coverage dragged to 0.866–0.883.
- **S_part (partition alone, the Exp-3 signal / 1/Λ analog): mediocre.**
  Ratios 0.51–0.83 on shifted streams, 2.3 on C0 — an order of magnitude
  worse than the product form; loses to plain T_PID.

So the load-bearing object is the **product form √(dispersion × inverse
partition mass)** — the functional that the Lévy operator's Poisson structure
*derives* (σ̂ = √(trΣ_V · φ(Λ)), Prop. 1) and that we then *transplanted* by
analogy into the softmax readout. Neither classic softmax uncertainty signal
(entropy, partition function alone) finds it.

## 4. Consequences (committed in the protocol, executed now)

1. The **"only the Lévy form gives you this" framing is withdrawn** for the
   scale-conditioned conformal PID result. The capability is
   attention-general.
2. The salvage paper declared in K-GENERAL is the honest one: **"attention-
   analytic scales harden conformal PID"** — any attention layer, softmax
   included, already computes a per-query scale √(value-dispersion ×
   inverse-partition) that, driving a PID conformal controller, removes the
   width tax and cuts post-shift coverage debt by 10–50× against the
   width-matched frontier, while entropy and partition-mass scales fail. The
   Lévy operator is the *theory* that predicted the form (it is a derived
   quantity there, an analogy here); σ̂_soft shares the headline.
3. Standing of the research line: after this test, **no pre-registered result
   remains that a matched softmax control cannot reproduce**. The Lévy
   operator's surviving distinct contributions are (a) the derivation that
   *found* the σ̂ form, (b) the τ-thinning law (Prop. 1) verified on nuPlan
   partial-loss, (c) exact-sampling semantics — with the sampling direction
   itself closed as negative. Any future "capability you cannot have
   otherwise" claim must pass a matched-control test *before* being drafted.

## 5. Assets

- `results_conf4_{C0,C1,C2,C4}_seed{0..4}.json` (20 runs, both sides, full
  traces), `SOFTSCALE_SUMMARY.json`, `SOFTSCALE_TABLE.txt`
- `soft_s0..4.pt` + `soft_s*_train.json` (the matched softmax controls)
- `run_conf4_softscale.py` (harness + selftests), `DECLARED_SOFTSCALE.md`
- archive: `conf4_out.tgz` (13.5 MB)

Line cost to date ≈ $22.1 (this test: $0.40).
