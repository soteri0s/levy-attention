"""Emit tab_sparsity.tex (the REV1c context-thinning sweep) from the REV1/REV1b/REV1c JSONs."""
import json, glob, numpy as np, os
C = "results_final_c"; R1 = "results_final"; RB = "results_final_b"
def ms(v, d=3):
    v = np.array(v, float); return f"{v.mean():.{d}f}" + "{\\scriptstyle\\pm" + f"{v.std(ddof=1):.{d}f}" + "}"
def w90(c): return c["conformal_AB"]["conf@90"]["median_width"]
rows = []
for ds, name in (("physionet", "PhysioNet"), ("ushcn", "USHCN")):
    rows.append(f"\\multicolumn{{12}}{{@{{}}l}}{{\\emph{{{name}}}}}\\\\")
    for rho in (0.0, 0.3, 0.5, 0.7):
        if rho == 0.0:
            R = [json.load(open(f"{R1}/rev1_{ds}_seed{k}.json")) for k in range(5)]
            B = [json.load(open(f"{RB}/rev1b_{ds}_seed{k}.json")) for k in range(5)]
            lev = [r["scores"]["levy"] for r in R]; sof = [b["results"]["softmax"]["scores"] for b in B]
            lmae = [r["stream_mae"]["levy"] for r in R]; smae = [b["softmax_test_mae"] for b in B]
            lam = [r["lambda_quantiles_test"]["0.5"] for r in R]; ctx = "--"
        else:
            R = [json.load(open(f"{C}/rev1c_{ds}_rho{rho}_seed{k}.json")) for k in range(5)]
            lev = [r["scores"]["levy"] for r in R]; sof = [r["scores"]["softmax"] for r in R]
            lmae = [r["levy_test_mae"] for r in R]; smae = [r["softmax_test_mae"] for r in R]
            lam = [r["lambda_quantiles_test"]["0.5"] for r in R]; ctx = f"{np.mean([r['context_size_test']['mean'] for r in R]):.0f}"
        lD = [l["Dg"]["ause"] for l in lev]; sD = [s["Dg"]["ause"] for s in sof]
        lW = [w90(l["Dg"]) for l in lev]; sW = [w90(s["Dg"]) for s in sof]
        lSg = [l["sigma_g"]["ause"] for l in lev]; uS = [l["U"]["spearman"] for l in lev]
        ahead = sum(a < b for a, b in zip(lD, sD)); narrower = sum(a < b for a, b in zip(lW, sW)); sg = sum(a < b for a, b in zip(lSg, lD))
        rows.append(f"{rho:.1f} & {ctx} & {np.mean(lam):.0f} & ${ms([s/l for s,l in zip(smae,lmae)])}$ & ${ms(lD)}$ & ${ms(sD)}$ & {ahead}/5 & ${ms(lW,2)}$ & ${ms(sW,2)}$ & {narrower}/5 & ${ms(uS,2)}$ & {sg}/5 \\\\")
tex = r"""\begin{table}[t]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Thinning the context (pre-registered sweep; \cref{app:details}). After the $30\%$ targets are drawn exactly as in \cref{tab:unified_phys,tab:unified_ushcn}, a fraction $\rho$ of the remaining context is dropped, in training and at test, and the L\'evy model and its cosine-softmax sibling are retrained; $\rho=0$ is the two tables above. Five seeds, mean$\pm$std. ctx: context observations per test record; $\tilde\Lambda$: median test evidence of the L\'evy model; MAE ratio: control over L\'evy. AUSE and split-conformal median width at $90\%$ (nominal coverage on every row) of the projected disagreement $\Dg$ on each model's own errors, with the count of seeds in which the L\'evy layer is ahead or narrower; $\rho_S(1/\Lambda)$: Spearman of the evidence factor alone with $|$error$|$; $\sigg\prec\Dg$: seeds in which the projected deviation out-ranks the projected disagreement on the L\'evy model.}
\label{tab:sparsity}
\begin{tabular}{@{}lccccccccccc@{}}
\toprule
$\rho$ & ctx & $\tilde\Lambda$ & MAE ratio & \multicolumn{3}{c}{AUSE$\downarrow$: L\'evy / control / L\'evy ahead} & \multicolumn{3}{c}{width@90$\downarrow$: L\'evy / control / L\'evy narrower} & $\rho_S(1/\Lambda)$ & $\sigg\prec\Dg$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open("build/tab_sparsity.tex", "w").write(tex)
print(tex)
