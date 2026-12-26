"""Emit the unified LaTeX tables straight from the REV1/REV1b JSONs."""
import json, glob, numpy as np, sys
R1 = "results_final"; RB = "results_final_b"
def load(ds):
    r = [json.load(open(f)) for f in sorted(glob.glob(f"{R1}/rev1_{ds}_seed*.json"))]
    b = [json.load(open(f)) for f in sorted(glob.glob(f"{RB}/rev1b_{ds}_seed*.json"))]
    return r, b
def ms(v, d=3):
    v = np.array(v, float)
    return f"{v.mean():.{d}f}" + "{\\scriptstyle\\pm" + f"{v.std(ddof=1):.{d}f}" + "}"
def pct(v):
    v = np.array(v, float); return "$" + f"{v.mean():+.1f}" + "{\\scriptstyle\\pm" + f"{v.std(ddof=1):.1f}" + "}\\%$"
def card_rows(rs, stream, sig, get=lambda R, st, sg: R["scores"][st][sg]):
    cs = [get(R, stream, sig) for R in rs]
    return (ms([c["spearman"] for c in cs]), ms([c["ause"] for c in cs]), ms([c["crps"] for c in cs]),
            ms([c["gauss@90"]["coverage"] for c in cs]), ms([c["conformal_AB"]["conf@90"]["median_width"] for c in cs], 2))
def dmae(rs, stream):
    return pct([(R["stream_mae"][stream] - R["stream_mae"]["levy"]) / R["stream_mae"]["levy"] * 100 for R in rs])
def dmae_b(bs, rs, stream):
    return pct([(B[f"{stream}_test_mae"] - R["stream_mae"]["levy"]) / R["stream_mae"]["levy"] * 100 for B, R in zip(bs, rs)])

def table(ds, label, caption):
    rs, bs = load(ds)
    L = []
    def row(name, passes, dm, cells, bold=()):
        c = list(cells)
        for k in bold: c[k] = "\\mathbf{" + c[k] + "}"
        L.append(f"{name} & {passes} & {dm} & $" + "$ & $".join(c) + "$ \\\\")
    L.append("\\multicolumn{8}{@{}l}{\\emph{Data-only heuristics (no model)}}\\\\")
    for sig, name in (("dt_same", "time gap, same variable"), ("dens_win_neg", "windowed density")):
        row(name, "0", "--", card_rows(rs, "levy", sig))
    L.append("\\midrule\\multicolumn{8}{@{}l}{\\emph{L\\'evy model, free signals (one deterministic pass)}}\\\\")
    for sig, name in (("U", "$1/\\Lambda_q$ (evidence only)"), ("sigma", "$\\sighat(q)$ (combined, head mean)"),
                      ("trSigmaV", "$\\tr\\SigV(q)$ (disagreement)"), ("Dg", "$\\Dg(q)$ (projected disagreement)"),
                      ("decomp[Dg,U]", "$\\sqrt{a\\Dg{+}b/\\Lambda_q{+}c}$, fitted (\\cref{eq:scale_dg})"),
                      ("sigma_g", "$\\sigg(q)$ (projected deviation)")):
        row(name, "1", "--", card_rows(rs, "levy", sig))
    row("$K$-draw spread ($K{=}8$)", "$1{+}8$", "--", card_rows(rs, "levy", "k_draw"))
    L.append("\\midrule\\multicolumn{8}{@{}l}{\\emph{L\\'evy model, frozen-model baselines}}\\\\")
    for sig, name, p in (("ddu", "DDU-style feature density", "1"), ("laplace", "last-layer Laplace", "1"),
                         ("mc_dropout", "MC dropout (20 passes)", "20"), ("posthoc", "post-hoc variance head (labels)", "1")):
        row(name, p, "--", card_rows(rs, "levy", sig))
    L.append("\\midrule\\multicolumn{8}{@{}l}{\\emph{Cosine-softmax control (the paper's matched control), own predictions}}\\\\")
    dm = dmae(rs, "softmax")
    for sig, name in (("vdisp", "value dispersion $D$"), ("sqrtDZ", "$\\sqrt{D/Z}$ (transplanted $\\sighat$)"), ("sqrtDkish", "$\\sqrt{D\\sum_i\\alpha_i^2}$ (Kish)")):
        row(name, "1", dm, card_rows(rs, "softmax", sig))
    dmb = dmae_b(bs, rs, "softmax")
    for sig, name in (("Dg", "$\\Dg$ (projected disagreement)"), ("sigma_g", "$\\sigg$ (projected, $1/Z_h$ in $\\varphi$)")):
        row(name, "1", dmb, card_rows(bs, "softmax", sig, get=lambda B, st, sg: B["results"][st]["scores"][sg]))
    L.append("\\midrule\\multicolumn{8}{@{}l}{\\emph{Dot-product softmax control (standard attention), own predictions}}\\\\")
    dm = dmae(rs, "dotsoftmax"); dmb = dmae_b(bs, rs, "dotsoftmax")
    for sig, name in (("vdisp", "value dispersion $D$"), ("sqrtDZ", "$\\sqrt{D/Z}$ (transplanted $\\sighat$)")):
        row(name, "1", dm, card_rows(rs, "dotsoftmax", sig))
    row("$\\Dg$ (projected disagreement)", "1", dmb, card_rows(bs, "dotsoftmax", "Dg", get=lambda B, st, sg: B["results"][st]["scores"][sg]))
    L.append("\\midrule\\multicolumn{8}{@{}l}{\\emph{Estimators that change the model or fit on labelled targets, own predictions}}\\\\")
    row("deep ensemble ($5\\times$ models)", "5", dmae(rs, "ensemble"), card_rows(rs, "ensemble", "spread"))
    row("Gaussian-NLL head", "1", dmae(rs, "nll"), card_rows(rs, "nll", "sigma"))
    row("$\\beta$-NLL head ($\\beta{=}0.5$)", "1", dmae(rs, "betanll"), card_rows(rs, "betanll", "sigma"))
    row("TNP-D, natively probabilistic", "1", dmae(rs, "tnp"), card_rows(rs, "tnp", "sigma"))
    mae = ms([R["stream_mae"]["levy"] for R in rs], 4)
    head = r"""\begin{table}[t]
\centering\scriptsize
\setlength{\tabcolsep}{2.4pt}
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{@{}lccccccc@{}}
\toprule
\textbf{Signal} & \textbf{Passes} & $\Delta$\textbf{MAE} & \textbf{Spearman} $\rho\uparrow$ & \textbf{AUSE}$\downarrow$ & \textbf{CRPS}$\downarrow$ & \textbf{cov@90 (G)} & \textbf{width@90 (C)}$\downarrow$ \\
\midrule
"""
    return head + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", mae

cap_p = r"PhysioNet 2012 interpolation ($30\%$ masking): every estimator under both criteria, five seeds (one training per seed, the seed redrawing split, masking and initialisation), mean$\pm$std. Ranking: Spearman $\rho$ and AUSE against the row's own errors. Interval quality: CRPS of the validation-calibrated Gaussian, coverage of its nominal-$90\%$ interval (G), and the median width of the split-conformal $90\%$ interval (C), whose coverage is nominal by construction ($0.90{\pm}0.01$ on every row; \cref{tab:conformal}) so that width is the informative number. Every row receives the same treatment: robust standardisation of the signal, an affine scale fitted by CRPS on one half of the validation records, the conformal quantile on the other half; the decomposition row fits \cref{eq:scale_dg} instead, whose $b$ and $c$ come out at or near zero. Passes: forward passes at inference. $\Delta$MAE: test-MAE change against the L\'evy point model (L\'evy MAE $MAEP$); rows marked -- read that model's own predictions. The projected rows of the two controls come from the same recipe and seeds, retrained (\cref{app:details})."
cap_u = r"USHCN interpolation in the sparse regime ($30\%$ masking), same protocol, five seeds. L\'evy MAE $MAEU$."
tp, mp = table("physionet", "tab:unified_phys", cap_p)
tu, mu = table("ushcn", "tab:unified_ushcn", cap_u)
tp = tp.replace("$MAEP$", "$" + mp + "$"); tu = tu.replace("$MAEU$", "$" + mu + "$")
open("build/tab_unified_phys.tex", "w").write(tp); open("build/tab_unified_ushcn.tex", "w").write(tu)
print(tp[:3000])
