# REV1b tables (projected disagreement on the softmax controls)

### physionet (5 seeds; own errors unless stated)

| model | signal | Spearman | AUSE | CRPS | conf. width@90 (A/B) | conf. cov@90 |
|---|---|---|---|---|---|---|
| Lévy (REV1) | sigma | 0.123 ± 0.026 | 0.537 ± 0.024 | 0.244 ± 0.007 | 1.378 ± 0.033 | 0.904 ± 0.002 |
| Lévy (REV1) | trSigmaV | 0.215 ± 0.056 | 0.437 ± 0.029 | 0.243 ± 0.007 | 1.331 ± 0.042 | 0.901 ± 0.001 |
| Lévy (REV1) | Dg | 0.302 ± 0.020 | 0.396 ± 0.016 | 0.240 ± 0.006 | 1.218 ± 0.025 | 0.901 ± 0.003 |
| Lévy (REV1) | sigma_g | 0.303 ± 0.012 | 0.389 ± 0.017 | 0.239 ± 0.006 | 1.274 ± 0.025 | 0.902 ± 0.001 |
| softmax | sqrtDZ | 0.109 ± 0.036 | 0.541 ± 0.032 | 0.234 ± 0.010 | 1.298 ± 0.048 | 0.903 ± 0.002 |
| softmax | vdisp | 0.155 ± 0.010 | 0.464 ± 0.010 | 0.234 ± 0.009 | 1.246 ± 0.057 | 0.901 ± 0.004 |
| softmax | Dg | 0.345 ± 0.011 | 0.355 ± 0.006 | 0.229 ± 0.009 | 1.118 ± 0.046 | 0.900 ± 0.003 |
| softmax | sigma_g | 0.363 ± 0.014 | 0.338 ± 0.009 | 0.227 ± 0.009 | 1.149 ± 0.064 | 0.900 ± 0.002 |
| softmax | sigma_g_kish | 0.267 ± 0.011 | 0.412 ± 0.007 | 0.230 ± 0.009 | 1.237 ± 0.050 | 0.901 ± 0.002 |
| dotsoftmax | sqrtDZ | 0.044 ± 0.045 | 0.612 ± 0.031 | 0.240 ± 0.006 | 1.385 ± 0.021 | 0.902 ± 0.004 |
| dotsoftmax | vdisp | 0.074 ± 0.019 | 0.547 ± 0.011 | 0.240 ± 0.006 | 1.369 ± 0.029 | 0.902 ± 0.004 |
| dotsoftmax | Dg | 0.310 ± 0.018 | 0.404 ± 0.021 | 0.234 ± 0.006 | 1.164 ± 0.021 | 0.901 ± 0.004 |
| dotsoftmax | sigma_g | 0.176 ± 0.011 | 0.484 ± 0.009 | 0.238 ± 0.006 | 1.316 ± 0.020 | 0.902 ± 0.004 |
| dotsoftmax | sigma_g_kish | 0.323 ± 0.011 | 0.382 ± 0.014 | 0.234 ± 0.006 | 1.228 ± 0.022 | 0.901 ± 0.002 |

| cross-model (Spearman / AUSE) | vs Lévy errors | vs this softmax's errors |
|---|---|---|
| softmax Dg | 0.329 ± 0.009 / 0.358 ± 0.011 | 0.345 ± 0.011 / 0.355 ± 0.006 |
| softmax sigma_g | 0.347 ± 0.020 / 0.341 ± 0.015 | 0.363 ± 0.014 / 0.338 ± 0.009 |
| softmax sqrtDZ | 0.115 ± 0.036 / 0.531 ± 0.026 | 0.109 ± 0.036 / 0.541 ± 0.032 |
| softmax vdisp | 0.164 ± 0.012 / 0.454 ± 0.007 | 0.155 ± 0.010 / 0.464 ± 0.010 |
| Lévy Dg (vs softmax) | 0.302 ± 0.020 / 0.396 ± 0.016 | 0.290 ± 0.018 / 0.410 ± 0.012 |
| Lévy sigma_g (vs softmax) | 0.303 ± 0.012 / 0.389 ± 0.017 | 0.293 ± 0.012 / 0.402 ± 0.014 |
| Lévy trSigmaV (vs softmax) | 0.215 ± 0.056 / 0.437 ± 0.029 | 0.211 ± 0.052 / 0.446 ± 0.026 |
| dotsoftmax Dg | 0.269 ± 0.015 / 0.411 ± 0.010 | 0.310 ± 0.018 / 0.404 ± 0.021 |
| dotsoftmax sigma_g | 0.152 ± 0.021 / 0.484 ± 0.010 | 0.176 ± 0.011 / 0.484 ± 0.009 |
| dotsoftmax sqrtDZ | 0.030 ± 0.038 / 0.607 ± 0.030 | 0.044 ± 0.045 / 0.612 ± 0.031 |
| dotsoftmax vdisp | 0.068 ± 0.022 / 0.545 ± 0.012 | 0.074 ± 0.019 / 0.547 ± 0.011 |
| Lévy Dg (vs dotsoftmax) | 0.302 ± 0.020 / 0.396 ± 0.016 | 0.294 ± 0.017 / 0.410 ± 0.011 |
| Lévy sigma_g (vs dotsoftmax) | 0.303 ± 0.012 / 0.389 ± 0.017 | 0.295 ± 0.014 / 0.402 ± 0.016 |
| Lévy trSigmaV (vs dotsoftmax) | 0.215 ± 0.056 / 0.437 ± 0.029 | 0.199 ± 0.057 / 0.454 ± 0.030 |

```json
{
 "K1_soft_Dg_le_levy_Dg_ause": "5/5",
 "K1_soft_Dg_le_levy_Dg_width90": "5/5",
 "K1_verdict": "projection transfers to the cosine control",
 "K2_levy_Dg_ranks_soft_err_better_than_soft_Dg_ranks_levy_err": "0/5",
 "K3_dot_Dg_le_levy_Dg_ause": "2/5",
 "K3_verdict": "bounded kernel essential even with the projection",
 "softmax_mae_vs_levy": "0.950 \u00b1 0.030"
}
```

### ushcn (5 seeds; own errors unless stated)

| model | signal | Spearman | AUSE | CRPS | conf. width@90 (A/B) | conf. cov@90 |
|---|---|---|---|---|---|---|
| Lévy (REV1) | sigma | 0.433 ± 0.257 | 0.404 ± 0.155 | 0.239 ± 0.021 | 1.042 ± 0.116 | 0.902 ± 0.009 |
| Lévy (REV1) | trSigmaV | 0.493 ± 0.161 | 0.341 ± 0.063 | 0.237 ± 0.020 | 1.094 ± 0.185 | 0.907 ± 0.006 |
| Lévy (REV1) | Dg | 0.630 ± 0.017 | 0.256 ± 0.012 | 0.237 ± 0.016 | 0.787 ± 0.038 | 0.903 ± 0.007 |
| Lévy (REV1) | sigma_g | 0.620 ± 0.014 | 0.268 ± 0.011 | 0.233 ± 0.018 | 0.860 ± 0.046 | 0.906 ± 0.009 |
| softmax | sqrtDZ | 0.338 ± 0.224 | 0.410 ± 0.105 | 0.243 ± 0.016 | 1.739 ± 0.796 | 0.901 ± 0.007 |
| softmax | vdisp | 0.284 ± 0.230 | 0.446 ± 0.157 | 0.245 ± 0.017 | 1.608 ± 0.800 | 0.903 ± 0.004 |
| softmax | Dg | 0.626 ± 0.016 | 0.264 ± 0.004 | 0.241 ± 0.018 | 0.884 ± 0.057 | 0.903 ± 0.008 |
| softmax | sigma_g | 0.629 ± 0.022 | 0.265 ± 0.014 | 0.234 ± 0.019 | 0.945 ± 0.078 | 0.901 ± 0.010 |
| softmax | sigma_g_kish | 0.631 ± 0.009 | 0.259 ± 0.010 | 0.233 ± 0.017 | 0.967 ± 0.078 | 0.902 ± 0.009 |
| dotsoftmax | sqrtDZ | 0.394 ± 0.155 | 0.521 ± 0.180 | 0.250 ± 0.017 | 1.186 ± 0.118 | 0.900 ± 0.012 |
| dotsoftmax | vdisp | 0.450 ± 0.166 | 0.417 ± 0.185 | 0.247 ± 0.015 | 1.342 ± 0.173 | 0.899 ± 0.012 |
| dotsoftmax | Dg | 0.611 ± 0.008 | 0.278 ± 0.020 | 0.247 ± 0.018 | 0.862 ± 0.076 | 0.901 ± 0.010 |
| dotsoftmax | sigma_g | 0.599 ± 0.006 | 0.297 ± 0.030 | 0.245 ± 0.018 | 0.897 ± 0.123 | 0.900 ± 0.012 |
| dotsoftmax | sigma_g_kish | 0.613 ± 0.014 | 0.274 ± 0.018 | 0.241 ± 0.017 | 1.027 ± 0.211 | 0.903 ± 0.011 |

| cross-model (Spearman / AUSE) | vs Lévy errors | vs this softmax's errors |
|---|---|---|
| softmax Dg | 0.608 ± 0.009 / 0.270 ± 0.003 | 0.626 ± 0.016 / 0.264 ± 0.004 |
| softmax sigma_g | 0.611 ± 0.012 / 0.272 ± 0.013 | 0.629 ± 0.022 / 0.265 ± 0.014 |
| softmax sqrtDZ | 0.337 ± 0.219 / 0.408 ± 0.102 | 0.338 ± 0.224 / 0.410 ± 0.105 |
| softmax vdisp | 0.277 ± 0.220 / 0.445 ± 0.153 | 0.284 ± 0.230 / 0.446 ± 0.157 |
| Lévy Dg (vs softmax) | 0.630 ± 0.017 / 0.256 ± 0.012 | 0.620 ± 0.021 / 0.261 ± 0.012 |
| Lévy sigma_g (vs softmax) | 0.620 ± 0.014 / 0.268 ± 0.011 | 0.612 ± 0.023 / 0.272 ± 0.011 |
| Lévy trSigmaV (vs softmax) | 0.493 ± 0.161 / 0.341 ± 0.063 | 0.502 ± 0.147 / 0.341 ± 0.056 |
| dotsoftmax Dg | 0.590 ± 0.024 / 0.293 ± 0.021 | 0.611 ± 0.008 / 0.278 ± 0.020 |
| dotsoftmax sigma_g | 0.585 ± 0.028 / 0.309 ± 0.031 | 0.599 ± 0.006 / 0.297 ± 0.030 |
| dotsoftmax sqrtDZ | 0.405 ± 0.164 / 0.516 ± 0.179 | 0.394 ± 0.155 / 0.521 ± 0.180 |
| dotsoftmax vdisp | 0.452 ± 0.163 / 0.416 ± 0.178 | 0.450 ± 0.166 / 0.417 ± 0.185 |
| Lévy Dg (vs dotsoftmax) | 0.630 ± 0.017 / 0.256 ± 0.012 | 0.621 ± 0.008 / 0.255 ± 0.011 |
| Lévy sigma_g (vs dotsoftmax) | 0.620 ± 0.014 / 0.268 ± 0.011 | 0.612 ± 0.014 / 0.266 ± 0.011 |
| Lévy trSigmaV (vs dotsoftmax) | 0.493 ± 0.161 / 0.341 ± 0.063 | 0.503 ± 0.143 / 0.335 ± 0.057 |

```json
{
 "K1_soft_Dg_le_levy_Dg_ause": "1/5",
 "K1_soft_Dg_le_levy_Dg_width90": "0/5",
 "K1_verdict": "projection does not transfer; the operator's field/intensity structure is required",
 "K2_levy_Dg_ranks_soft_err_better_than_soft_Dg_ranks_levy_err": "4/5",
 "K3_dot_Dg_le_levy_Dg_ause": "0/5",
 "K3_verdict": "bounded kernel essential even with the projection",
 "softmax_mae_vs_levy": "1.008 \u00b1 0.012"
}
```
