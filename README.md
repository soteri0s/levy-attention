# Lévy Attention: Deriving Free Predictive Uncertainty for Continuous-Time Attention

Code, pre-registered protocols, per-query arrays, raw results, and interactive in-browser demo for

> Sotirios Chatzis and Loukas Papadoulas. **Lévy Attention: Deriving Free Predictive Uncertainty for Continuous-Time Attention.** *Transactions on Machine Learning Research*, 2027. [OpenReview](https://openreview.net/forum?id=FLs6HtrTG8)

Deep models for irregularly-sampled multivariate time series (IMTS) answer queries at arbitrary continuous timestamps, yet report nothing about how far each answer can be trusted. **Lévy Attention** formulates cross-attention as stochastic integration against an inhomogeneous Poisson random measure whose intensity is the query–key compatibility over a continuous `(time × channel)` index space. Its expectation reduces to a mollified cosine-kernel attention (training with exact gradients), while its exact second moment preserves both the total compatibility mass (*evidence*, $\Lambda_q$) and the attended value spread (*disagreement*, $\operatorname{tr}\mathbf{\Sigma}_V(q)$). Carrying this second moment through the prediction head yields a free predictive scale—the head-projected disagreement $D_g(q) = g^\top \mathbf{\Sigma}_V(q) g$—read in one backward pass through the head, with no auxiliary head, no extra forward passes, and no change to the training loss.

---

## Interactive in-browser demo (no Python, no server)

Open [`demo/levy_demo.html`](demo/levy_demo.html) directly in any modern browser. It runs a trained PhysioNet ICU checkpoint client-side via ONNX Runtime Web on a real held-out patient record: click anywhere on the canvas to add an observation or click an existing dot to remove it, and watch both the continuous-time prediction and the single-pass calibrated uncertainty band update live.

---

## Repository layout

```text
code/
  levy_layer.py                  Lévy Attention operator + cosine/dot-product softmax controls
  model.py                       continuous-time IMTS transformer backbone + cross-attention decode
  model_depth.py                 stacked multi-layer Lévy / cosine-softmax encoder+decoder (§5.7)
  eval_uncertainty.py            AUSE, Spearman, closed-form Gaussian CRPS, interval metrics
  test_pilot.py                  unit tests (grid identity, MC mean/variance, counterexample)
  rev1_lib.py, rev3_lib.py       calibration, record-level split conformal, projected read-outs,
                                 log-correlation dilution, reliability & thinning diagnostics
  run_rev1.py, run_rev1b.py,     runners for the pre-registered interpolation, control read-out,
  run_rev1c.py, run_rev3_depth.py  context-thinning, and multi-layer depth suites
  score_rev1*.py, score_rev2.py, mechanical criteria scorers & record-weighted conformal rescorer
  score_rev3_depth.py
  mktables*.py, mk_rev2.py       LaTeX table generators straight from the stored JSONs
  verify_claims.py, claims_rev2.py CPU claim verifiers printing every headline number in the paper
  data_physionet.py,             public PhysioNet 2012 and USHCN loaders (auto-download on first use)
  data_ushcn_interp.py
  run_csdi_protocol.py,          CSDI imputation adapter (Table 9), PhysioNet set-b cohort screening
  run_cohort_full5.py, ...       (Table 10), ablations (Table 11), stress test (Figure 3)
  e1/                            t-PatchGNN benchmark adapter & output-block transplant (Tables 1–3)
  shift_study/                   Appendix C online conformal (ACI / PID) distribution-shift runners
demo/
  levy_demo.html                 self-contained interactive browser demo (ONNX Runtime Web)
protocols/                       pre-registered protocols, fingerprints, deviation logs & scored reports
results/
  rev1/, rev1b/, rev1c/          JSON scores + per-query validation/test .npz arrays (Tables 4–8, 15–16)
  rev2/                          record-level (hierarchical) split-conformal rescoring JSONs (Tables 6, 17–18)
  rev3/                          depth & grid-resolution JSONs + per-query .npz arrays (Table 12)
  initial/                       raw JSONs for forecasting, transplant, CSDI, cohort, ablations & stress test
  shift_study/                   Appendix C stream summaries and per-seed JSON outputs
  latex_tables/                  generated LaTeX tables
```

---

## Quick checks & zero-GPU verification (CPU only, no dataset download)

Every number in Tables 4–8, 12, and 15–18 can be recomputed directly from the stored per-query `.npz` arrays and JSON outputs without a GPU:

```bash
pip install numpy scipy torch scikit-learn

# 1. Operator unit tests (Appendix D: T1–T6) and pre-registered selftests
python code/test_pilot.py
python code/run_rev1.py --selftest            # expected fingerprint: 9a74b4cf692c
python code/run_rev3_depth.py --selftest      # expected fingerprint: 9c4372fee8d7
python code/score_rev2.py --selftest          # hierarchical vs pooled split-conformal check (T5')

# 2. Verify claims & regenerate tables from the stored results/arrays (no GPU)
python code/verify_claims.py                  # interpolation, dilution, thinning & cross-model claims
python code/claims_rev2.py                    # record-level conformal widths, coverages & interval scores
python code/mk_rev2.py                        # regenerates Tables 4, 5, 6, 8, 17, 18 in results/latex_tables/
python code/score_rev3_depth.py               # scores the multi-layer depth & 32x16 grid study (Table 12)
```

To re-run the full record-weighted conformal rescoring from the raw per-query `.npz` arrays (`results/rev1*/arrays/*.npz`):

```bash
python code/score_rev2.py --run
```

---

## Paper table & figure map

| Paper object | Raw results / arrays | Runner / scorer script |
|---|---|---|
| **Table 1** (forecasting MSE) | `results/initial/tab01_03_acc_uncfore/` | `code/e1/train_e1.py`, `code/e1/levy_forecaster.py` |
| **Table 2** (t-PatchGNN transplant) | `results/initial/tab02_transplant/` | `code/e1/train_e1.py` |
| **Table 3** (forecasting $\rho$ / AUSE) | `results/initial/tab01_03_acc_uncfore/` | `code/e1/eval_uncertainty.py` |
| **Tables 4 & 5** (PhysioNet & USHCN suites) | `results/rev1/`, `results/rev1b/`, `results/rev2/` | `code/run_rev1.py`, `code/run_rev1b.py`, `code/mk_rev2.py` |
| **Table 6** (split-conformal intervals) | `results/rev2/*_rev2.json` | `code/score_rev2.py`, `code/mk_rev2.py` |
| **Table 7** (cross-model read-out scoring) | `results/rev1/`, `results/rev1b/` | `code/mktables2.py`, `code/verify_claims.py` |
| **Table 8** (context-thinning sweep) | `results/rev1c/`, `results/rev2/` | `code/run_rev1c.py`, `code/mk_rev2.py` |
| **Table 9** (CSDI imputation protocol) | `results/initial/tab07_csdi/` | `code/run_csdi_protocol.py` |
| **Table 10** (PhysioNet set-b cohort triage) | `results/initial/tab08_cohort/` | `code/run_cohort_full5.py` |
| **Table 11** (ablations & layer cost) | `results/initial/tab09_ablations/` | `code/run_final_suite.py`, `code/bench_layer.py` |
| **Table 12** (multi-layer depth & $32\times 16$ grid) | `results/rev3/` (+ `results/rev3/arrays/`) | `code/run_rev3_depth.py`, `code/score_rev3_depth.py` |
| **Tables 13 & 14** (forecasting baseline rerun) | `results/initial/tab10_forebl/` | `code/e1_bl.py` |
| **Tables 15 & 16** (dilution & Bernoulli thinning) | `results/rev1/`, `results/rev1b/` | `code/run_rev1.py`, `code/verify_claims.py` |
| **Tables 17 & 18** (conformal procedures, $e^2$ & location–scale) | `results/rev2/` | `code/score_rev2.py`, `code/mk_rev2.py` |
| **Appendix C** (online conformal under shift) | `results/shift_study/` | `code/shift_study/run_conf*.py` |
| **Figure 3** (coverage-degradation stress test) | `results/initial/fig03_stress/stress.json` | `code/demo_wow.py` |

---

## Reproducing the GPU training suites from scratch

Datasets are public and are not shipped in this repository: `code/data_physionet.py` and `code/data_ushcn_interp.py` download PhysioNet 2012 and USHCN automatically on first run; Human Activity and the forecasting benchmark splits are fetched via `code/e1/setup_e1.sh` (which clones the unmodified [t-PatchGNN](https://github.com/usail-hkust/t-PatchGNN) pipeline). Every experiment runs on a single consumer GPU.

```bash
cd code

# Main interpolation & baseline suite (PhysioNet & USHCN, 5 seeds)
for ds in physionet ushcn; do
  for s in 0 1 2 3 4; do
    python run_rev1.py  --dataset $ds --seed $s
    python run_rev1b.py --dataset $ds --seed $s
    for rho in 0.3 0.5 0.7; do
      python run_rev1c.py --dataset $ds --rho $rho --seed $s
    done
  done
done

# Multi-layer depth & 32x16 grid resolution study (5 seeds)
for ds in physionet ushcn; do
  for s in 0 1 2 3 4; do
    python run_rev3_depth.py --dataset $ds --seed $s --arm all --out-dir ../results/rev3
  done
done
for s in 0 1 2 3 4; do
  python run_rev3_depth.py --dataset physionet --seed $s --arm K5 --out-dir ../results/rev3
done
```
