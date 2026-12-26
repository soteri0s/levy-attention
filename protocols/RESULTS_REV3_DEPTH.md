# RESULTS_REV3_DEPTH — executed 2026-11-03 (Nicosia 19:13–21:50)

Protocol: `DECLARED_REV3_DEPTH.md` (written 2026-11-03 before the runner; deviations dated inside it).
Runner `run_rev3_depth.py`, fingerprint `9c4372fee8d7`; selftest 20/20 PASS on CPU here and on the pod.
Pod: RunPod secure A40 (48 GB), $0.59/h, 2 h 41 min, **$1.58**. USHCN and PhysioNet loops in parallel; K5 launched
after USHCN finished. 35 runs (A1/A2/C1 × 2 datasets × 5 seeds + K5 × 5), no error, no OOM, no nan.
Scorer `score_rev3_depth.py` against the REV1 (A0), REV1b (C0) and rev2_out (HCP widths) anchors → `REV3_SCORE.md`,
`REV3_CRITERIA.json`. Outputs: `rev3_json_logs.tgz` (JSON + logs) and `rev3_npz.tgz` (per-query arrays, 223 MB).

## Headline (five seeds, mean±std; AUSE and width = decode-layer D_g on own errors; width = record-level conformal 90%)

| arm | Lévy layers | PhysioNet MAE / AUSE / width | USHCN MAE / AUSE / width |
|---|---|---|---|
| A0 reference (dot×3 + Lévy) | 1 | 0.318±.008 / 0.396±.016 / 1.26±.03 | 0.300±.017 / 0.256±.012 / 0.82±.05 |
| A2 (dot×2, Lévy + Lévy) | 2 | 0.310±.006 / 0.387±.005 / 1.23±.03 | 0.305±.016 / 0.260±.014 / 0.87±.05 |
| A1 (Lévy×3 + Lévy) | 4 | 0.304±.008 / 0.394±.014 / 1.20±.02 | 0.304±.018 / 0.263±.011 / 0.86±.07 |
| C0 reference control | 0 | 0.302±.012 / 0.355±.006 / 1.16±.05 | 0.303±.019 / 0.264±.004 / 0.91±.06 |
| C1 (cosine×3 + cosine) | 0 | 0.294±.004 / 0.362±.006 / 1.14±.03 | 0.302±.019 / 0.258±.015 / 0.92±.12 |
| K5 (A0, grid 32×16) | 1 | 0.315±.007 / 0.356±.004 / 1.20±.03 | — |

## Criteria as scored

- **K1 accuracy.** PhysioNet: A1/A0 = 0.956 (better in 5/5; per seed .967 .929 .963 .959 .960), A2/A0 = 0.977,
  A1/C1 = 1.033. USHCN: A1/A0 = 1.013 (per seed 1.012 1.041 1.014 0.987 1.011), A2/A0 = 1.016, A1/C1 = 1.009.
- **K2 decode read-out survives depth.** PhysioNet A1 vs A0: ΔAUSE −0.002 (behind 1/5), width ratio 0.951 (wider 0/5)
  → **RESULTS DO NOT CHANGE**; A2 likewise (−0.010, 0.969). USHCN A1 vs A0: ΔAUSE +0.007 (behind 4/5, inside 0.02),
  width ratio 1.060 (wider 4/5) → **width one point outside the 5 % bar**; A2: +0.004, 1.068. Matched A1 vs C1:
  PhysioNet C1 ahead 5/5 on AUSE (0.362 vs 0.394) and narrower 5/5; USHCN AUSE tie (A1 ahead 1/5, Δ +0.005),
  A1 narrower in mean (0.946, 3/5). The regime rule of §5.4 holds at depth.
- **K3 where the read-out lives.** P3 TRUE on both datasets and all three stacked models: every encoder-layer read-out
  (U, U_noself, σ, trΣ_V / vdisp; layers 1–3; carried to the query by the decode mass) is behind the decode D_g in 5/5
  seeds. Best encoder read-out: PhysioNet enc2 trΣ_V AUSE 0.495 (decode 0.394); USHCN enc1 trΣ_V 0.626 (decode 0.263).
  Extended-scale weights of the encoder terms: ≤ 0.008 (PhysioNet enc0, no-self) and 0.000 elsewhere.
- **K4 thinning identity by layer.** Without the self term: within 1.2 % (PhysioNet) / 1.3 % (USHCN) at every layer
  and every π, re-encoded and frozen alike; decode layer within 0.5 %. With the self term the encoder ratios sit above 1
  by (1−π)κ_ii/Λ_i, up to 1.18 at the third block at π = 0.3 on PhysioNet (USHCN ≤ 1.013, where the self share is small).
  The paper now states the identity for fixed keys, reports the re-encoded measurement as such, and excludes the self
  term for encoder layers.
- **K5 dense-regime gap.** Gap to C0 on D_g AUSE: A0 +0.041 → K5 +0.001 (0.356±0.004 vs 0.355±0.006). Width 1.26 → 1.20
  (C0 1.16). MAE 0.315 (A0 0.318, C0 0.302). Declared prediction "narrows but does not close" was wrong on ranking:
  the gap closes; on width and accuracy it narrows. Mechanism (coarse-graining of the value field) confirmed.

## What goes into rev6

New §5.7 paragraphs "Depth" and "Grid resolution and the dense-regime gap", Table 12 (`tab_depth_r6.tex`); the
Limitations sentence on the single layer replaced; Proposition 2 followed by the fixed-keys / re-encoded clarification;
"Which layer to deploy" updated with the K5 result; Discussion and Reproducibility updated (four protocols).

## Deviations (dated)

- 2026-11-03, before the run: the four runner-level deviations recorded in `DECLARED_REV3_DEPTH.md` (self term is
  τκ(q_i,k_i); T2 checked as subset-sum 1e-6 + MC 1 %; decode per-token mass = κ_i/Σκ_j; re-encoded thinning keeps
  ≥ 1 observation per record).
- 2026-11-03, during the run: USHCN and PhysioNet loops were run concurrently on one GPU, and K5 concurrently with the
  PhysioNet loop, so the per-run wall-clock figures in the JSONs (`fwd s`) are not clean timings and are not used.
- 2026-11-03, scoring: `score_rev3_depth.py` patched to serialise numpy booleans (`default=` in `json.dump`); no
  numerical change.
