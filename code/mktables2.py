import json, glob, numpy as np
R1 = "results_final"; RB = "results_final_b"
def load(ds):
    return ([json.load(open(f)) for f in sorted(glob.glob(f"{R1}/rev1_{ds}_seed*.json"))],
            [json.load(open(f)) for f in sorted(glob.glob(f"{RB}/rev1b_{ds}_seed*.json"))])
def ms(v, d=3):
    v = np.array(v, float); return f"{v.mean():.{d}f}" + "{\\scriptstyle\\pm" + f"{v.std(ddof=1):.{d}f}" + "}"
def m(v, d=3): return f"{np.mean(v):.{d}f}"

# ---- conformal table (body)
rows = []
for ds, name in (("physionet", "PhysioNet"), ("ushcn", "USHCN")):
    rs, _ = load(ds)
    for sig, sname in (("sigma", "$\\sighat$"), ("Dg", "$\\Dg$"), ("sqrt_Dg", "$\\sqrt{\\Dg}$")):
        for lvl in ("80", "90", "95"):
            k = f"conf@{lvl}"
            leg = [R["scores"]["levy"][sig]["conformal_legacy_doubleuse"][k] for R in rs]
            ab = [R["scores"]["levy"][sig]["conformal_AB"][k] for R in rs]
            ba = [R["scores"]["levy"][sig]["conformal_BA"][k] for R in rs]
            pf = [R["scores"]["levy"][sig]["conformal_AB"].get(k + "_paramfree") for R in rs]
            cell = lambda xs: ("$" + ms([x["coverage"] for x in xs]) + "$ / $" + ms([x["median_width"] for x in xs], 2) + "$") if all(xs) else "--"
            rows.append(f"{name} & {sname} & {lvl}\\% & {cell(leg)} & {cell(ab)} & {cell(ba)} & {cell(pf) if sig in ('sigma','sqrt_Dg') else '--'} \\\\")
conf = r"""\begin{table}[t]
\centering\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Split-conformal intervals, five seeds, test coverage / median width. \emph{Submitted}: the scale $(a,b)$ and the quantile $Q_\alpha$ both computed on the full validation set, which breaks the split-conformal assumption that the score is fixed before calibration; kept for reference and carrying no guarantee. \emph{Split A$\to$B}: the scale fitted on one half of the validation records, the quantile on the other; \emph{B$\to$A} the reverse. \emph{Parameter-free}: the score $|y-\mu|/s$ with $s$ the raw signal and nothing fitted (for $\sqrt{\Dg}$ this is the recommended recipe of \cref{eq:scale_dg}; $\Dg$ itself is not a scale of the prediction, so its parameter-free column is empty). The interval depends on $(a,b)$ only through $b/a$, since $a$ is absorbed by $Q_\alpha$; the numbers show that this one leaked scalar changes nothing, but the split version is the one with the guarantee. $\Dg$ rows use the affine scale on the projected disagreement, as in \cref{tab:unified_phys}; $\sqrt{\Dg}$ rows the affine scale on its root.}
\label{tab:conformal}
\begin{tabular}{@{}llcllll@{}}
\toprule
& scale & level & submitted (double use) & split A$\to$B & split B$\to$A & parameter-free \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open("build/tab_conformal.tex", "w").write(conf)

# ---- cross-model table (body)
rows = []
for ds, name in (("physionet", "PhysioNet"), ("ushcn", "USHCN")):
    rs, bs = load(ds)
    c = lambda xs: "$" + ms([x["spearman"] for x in xs]) + "$ / $" + ms([x["ause"] for x in xs]) + "$"
    rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{name}}}}}\\\\")
    for sig, sname in (("trSigmaV", "$\\tr\\SigV$"), ("Dg", "$\\Dg$")):
        own = [R["scores"]["levy"][sig] for R in rs]; vs = [R["cross_model"]["levy_signals_vs_softmax_err"][sig] for R in rs]
        rows.append(f"L\\'evy {sname} & L\\'evy & {c(own)} & {c(vs)} \\\\")
    for sig, sname in (("vdisp", "$D$"), ("sqrtDZ", "$\\sqrt{D/Z}$")):
        own = [R["scores"]["softmax"][sig] for R in rs]; vs = [R["cross_model"]["softmax_signals_vs_levy_err"][sig] for R in rs]
        rows.append(f"cosine control {sname} & cosine control & {c(vs)} & {c(own)} \\\\")
    own = [B["results"]["softmax"]["scores"]["Dg"] for B in bs]; vs = [B["results"]["softmax"]["cross"]["soft_projected_vs_levy_err"]["Dg"] for B in bs]
    rows.append(f"cosine control $\\Dg$ & cosine control & {c(vs)} & {c(own)} \\\\")
    own = [B["results"]["dotsoftmax"]["scores"]["Dg"] for B in bs]; vs = [B["results"]["dotsoftmax"]["cross"]["soft_projected_vs_levy_err"]["Dg"] for B in bs]
    rows.append(f"dot-product control $\\Dg$ & dot control & {c(vs)} & (own errors) {c(own)} \\\\")
cross = r"""\begin{table}[t]
\centering\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Cross-model scoring (Spearman $\rho$ / AUSE), five seeds. Each signal is read from the model in the second column and scored against the errors of the L\'evy model and of the cosine-softmax control on the \emph{same} test queries (identical masking seed). This removes the own-errors confound of \cref{tab:unified_phys,tab:unified_ushcn}: a signal that ranks another model's errors well carries information about the queries, not only about its own predictor. Error correlation between the two models: $0.93$ (PhysioNet), $0.98$ (USHCN). The dot-product control's second cell is against its own errors.}
\label{tab:crossmodel}
\begin{tabular}{@{}llll@{}}
\toprule
\textbf{Signal} & \textbf{read from} & \textbf{vs L\'evy errors} & \textbf{vs cosine-control errors} \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open("build/tab_crossmodel.tex", "w").write(cross)

# ---- dilution ingredients + thinning (appendix)
rows = []
for ds, name in (("physionet", "PhysioNet"), ("ushcn", "USHCN")):
    rs, _ = load(ds)
    for pair, pname in (("levy[trSigmaV,U]", "L\\'evy $(\\tr\\SigV,\\,1/\\Lambda)$"), ("levy[Dg,U]", "L\\'evy $(\\Dg,\\,1/\\Lambda)$"), ("softmax[vdisp,partition]", "cosine control $(D,\\,1/Z)$")):
        xs = [R["dilution"][pair] for R in rs]
        agree = sum(x["lemma_predicts_dilution"] == x["observed_dilution"] for x in xs)
        rows.append(f"{name} & {pname} & ${ms([x['s_x'] for x in xs],2)}$ & ${ms([x['s_z'] for x in xs],2)}$ & ${ms([x['r_x'] for x in xs],2)}$ & ${ms([x['r_z'] for x in xs],2)}$ & ${ms([x['rho_xz'] for x in xs],2)}$ & ${ms([x['pred_corr_combined'] for x in xs],3)}$ & ${ms([x['actual_corr_combined'] for x in xs],3)}$ & {agree}/{len(xs)} \\\\")
dil = r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Ingredients of the rank-dilution lemma (\cref{lem:dilution}) on the test queries, five seeds: spreads $s_x,s_z$ of $\log(\text{disagreement})$ and $-\log(\text{evidence})$, their log-Pearson correlations $r_x,r_z$ with $\log|\text{error}|$, their mutual correlation $\rho_{xz}$, the lemma's predicted correlation of the combined log-signal against the measured one, and the number of seeds in which the lemma's sign prediction (combined worse than disagreement alone) agrees with the observed Spearman ordering.}
\label{tab:dilution}
\begin{tabular}{@{}llcccccccc@{}}
\toprule
& pair & $s_x$ & $s_z$ & $r_x$ & $r_z$ & $\rho_{xz}$ & predicted & measured & agree \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
rows = []
for ds, name in (("physionet", "PhysioNet"), ("ushcn", "USHCN")):
    rs, _ = load(ds)
    for pi in ("0.9", "0.7", "0.5", "0.3"):
        xs = [R["thinning"][pi] for R in rs]
        rows.append(f"{name} & {pi} & ${ms([x['mean_ratio_Lambda'] for x in xs],4)}$ & ${m([x['q05_ratio_Lambda'] for x in xs])}$--${m([x['q95_ratio_Lambda'] for x in xs])}$ & ${ms([x['mean_ratio_trS'] for x in xs],3)}$ & ${ms([x['mean_ratio_sigma_sqrtpi'] for x in xs],3)}$ \\\\")
thin = r"""\begin{table}[h]
\centering\scriptsize
\caption{Thinning identity (\cref{prop:thinning}) on the test sets, five seeds, three thinnings per level: the ratio $\Lambda^{\pi}_q/(\pi\Lambda_q)$ averaged over queries (with its per-query $5$--$95\%$ range), the ratio of $\tr\SigV$ after thinning to before, and the ratio $\sighat^{\pi}\sqrt{\pi}/\sighat$. The evidence scales exactly; the disagreement rises as the field coarsens, so $\sighat$ grows faster than $1/\sqrt{\pi}$.}
\label{tab:thinning}
\begin{tabular}{@{}llcccc@{}}
\toprule
& $\pi$ & mean $\Lambda^{\pi}/(\pi\Lambda)$ & per-query range & $\tr\SigV^{\pi}/\tr\SigV$ & $\sighat^{\pi}\sqrt{\pi}/\sighat$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open("build/tab_appendix_extra.tex", "w").write(dil + "\n" + thin)
print(conf[:1500]); print(cross[-900:])
