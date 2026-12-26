# DECLARED_REV1b — the projected disagreement on the softmax controls

Declared 2026-09-27 (evening), after RESULTS_REV1.md and before any data run.
Runner `run_rev1b.py`, fingerprint printed by `--selftest` (cce1c3267544); scored
by `score_rev1b.py` against the REV1 JSONs.

## Question

REV1's main result (R5) is that the head-projected disagreement
D_g = Σ_h g_hᵀ Σ_V^h g_h is the best free ranker and gives the narrowest valid
intervals on both datasets. It was measured only on the Lévy layer. A reviewer
will ask whether the projection, rather than the operator, carries the result.
Here the same read-out is taken from the paper's cosine-softmax control and
from the dot-product control, with Σ_V^soft = Σ_i α_i v_i v_iᵀ − a aᵀ, plus the
projected transplant √(Σ_h D_g,h/Z_h) and its Kish variant.

## What is fixed

The 10 controls are retrained with the REV1 recipe and seeds (checkpoints were
not saved); the REV1 Lévy test arrays (μ, y, D_g, σ̂_g, trΣ_V, σ̂) ship with the
package so that cross-model scoring is against the very model of REV1 on the
identical test queries (asserted by y-equality). Both criteria, A/B conformal,
same as REV1.

## Criteria (written before running)

- **K1.** "The projection transfers to the cosine control" iff softmax D_g ≤
  Lévy D_g on AUSE (own errors, same seed) in ≥3/5 seeds on a dataset. Width@90
  reported alongside. If it transfers on both datasets, the paper states the
  projection formula as a general recipe for bounded-kernel attention and the
  operator as its derivation; if it transfers on neither, the operator's
  field/intensity structure is named as what the projection needs; a split is
  reported as a split.
- **K2.** Cross-model on the same test queries: is Lévy D_g a better ranker of
  the softmax model's errors than softmax D_g is of the Lévy model's errors?
  Count of seeds; no threshold.
- **K3.** Dot-product control with the projection: D_g^dot ≤ Lévy D_g in ≥3/5
  seeds → "bounded kernel not essential once projected"; otherwise "essential
  even with the projection".

## Budget

10 seeds × 2 controls × ~2–5 min ≈ 40–80 min; < $1.

## Deviations (append-only)

- 2026-09-27: pod aayvcgdmehaoon (secure L4) lost its GPU at PhysioNet seed 2 (NVML unknown error, process hung at epoch 5); seeds 0-1 kept from that pod, seeds 2-4 and USHCN 0-4 rerun on a secure A40 with the same package. No change to any constant (fingerprint cce1c3267544 on all runs). Results in RESULTS_REV1.md §4.
