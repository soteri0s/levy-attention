"""Tables and claim checks for the second revision, from the REV2 rescoring JSONs.

1. Writes HCP-injected copies of the REV1/REV1b/REV1c JSONs into mk/results_final{,_b,_c}
   (conformal_AB / conformal_BA / *_paramfree replaced by the record-weighted numbers) and runs the
   unchanged table makers mktables.py / mktables3.py on them, so every other column is regenerated
   by the same code that produced rev4 and can be diffed against it.
2. Writes the new conformal tables and the squared-error / location-scale appendix table.
3. Prints every number the text quotes.
"""
import json, glob, os, sys, shutil, subprocess, copy, re
import numpy as np

_CODE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_CODE)
H = os.path.join(_REPO, "results", "latex_tables")
MK = os.path.join(H, "_mk_tmp")
LV = ("conf@80", "conf@90", "conf@95")


def ms(v, d=3):
    v = np.array(v, float)
    return f"{v.mean():.{d}f}" + "{\\scriptstyle\\pm" + f"{v.std(ddof=1):.{d}f}" + "}"


def rev2(base):
    return json.load(open(os.path.join(_REPO, "results", "rev2", f"{base}_rev2.json")))


def inject_card(card, r2sig):
    for tag in ("AB", "BA"):
        blk = card.get(f"conformal_{tag}")
        if blk is None:
            continue
        for k in LV:
            blk[k] = dict(r2sig[tag][f"hcp/{k}"])
            if f"{k}_paramfree" in blk:
                blk[f"{k}_paramfree"] = dict(r2sig[tag][f"hcp_pf/{k}"])


def build_injected():
    if os.path.exists(MK):
        shutil.rmtree(MK)
    for d in ("results_final", "results_final_b", "results_final_c", "build"):
        os.makedirs(f"{MK}/{d}")
    n = 0
    for f in sorted(glob.glob(os.path.join(_REPO, "results/rev1/rev1_*_seed[0-9].json"))):
        R = json.load(open(f)); base = os.path.basename(f)[:-5]; r2 = rev2(base)
        for st, sigs in r2["scores"].items():
            for sig, r2sig in sigs.items():
                inject_card(R["scores"][st][sig], r2sig); n += 1
        json.dump(R, open(f"{MK}/results_final/{base}.json", "w"))
    for f in sorted(glob.glob(os.path.join(_REPO, "results/rev1b/rev1b_*_seed[0-9].json"))):
        R = json.load(open(f)); base = os.path.basename(f)[:-5]; r2 = rev2(base)
        for st, sigs in r2["scores"].items():
            for sig, r2sig in sigs.items():
                inject_card(R["results"][st[2:]]["scores"][sig], r2sig); n += 1
        json.dump(R, open(f"{MK}/results_final_b/{base}.json", "w"))
    for f in sorted(glob.glob(os.path.join(_REPO, "results/rev1c/rev1c_*_seed[0-9].json"))):
        R = json.load(open(f)); base = os.path.basename(f)[:-5]; r2 = rev2(base)
        for st, sigs in r2["scores"].items():
            for sig, r2sig in sigs.items():
                inject_card(R["scores"][st][sig], r2sig); n += 1
        json.dump(R, open(f"{MK}/results_final_c/{base}.json", "w"))
    for s in ("mktables.py", "mktables3.py"):
        subprocess.run([sys.executable, os.path.join(_CODE, s)], cwd=MK, check=True, capture_output=True)
    print(f"injected {n} cards; regenerated unified + sparsity tables")


def runs(ds):
    return [rev2(f"rev1_{ds}_seed{k}") for k in range(5)]


def old(ds):
    return [json.load(open(os.path.join(_REPO, f"results/rev1/rev1_{ds}_seed{k}.json"))) for k in range(5)]


def cell(xs, cov="coverage_record"):
    return "$" + ms([x[cov] for x in xs]) + "$ / $" + ms([x["median_width"] for x in xs], 2) + "$"


def tab_conformal():
    rows = []
    for ds, name in (("physionet", "PhysioNet"), ("ushcn", "USHCN")):
        rs = runs(ds)
        for sig, sname in (("sigma", "$\\sighat$"), ("Dg", "$\\Dg$"), ("sqrt_Dg", "$\\sqrt{\\Dg}$")):
            for k in LV:
                ab = [R["scores"]["levy"][sig]["AB"][f"hcp/{k}"] for R in rs]
                ba = [R["scores"]["levy"][sig]["BA"][f"hcp/{k}"] for R in rs]
                pf = cell([R["scores"]["levy"][sig]["AB"][f"hcp_pf/{k}"] for R in rs]) if sig != "Dg" else "--"
                rows.append(f"{name} & {sname} & {k[5:]}\\% & {cell(ab)} & {cell(ba)} & {pf} \\\\")
    tex = r"""\begin{table}[t]
\centering\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Record-level split conformal (\cref{eq:conformal}), five seeds: coverage within a test record, averaged over test records (the quantity \cref{prop:hcp} guarantees), and median interval width. \emph{A$\to$B}: the scale fitted on one half of the validation records, the record-weighted quantile on the other; \emph{B$\to$A} the reverse. \emph{Parameter-free}: the score $|y-\mu|/s$ with $s$ the raw signal and nothing fitted (for $\sqrt{\Dg}$ this is the recommended recipe of \cref{eq:scale_dg}; $\Dg$ itself is not a scale of the prediction, so its parameter-free column is empty). The interval depends on the affine scale $(a,b)$ only through $b/a$, since $a$ is absorbed by $Q_\alpha$. $\Dg$ rows use the affine scale on the projected disagreement, as in \cref{tab:unified_phys}; $\sqrt{\Dg}$ rows the affine scale on its root. \Cref{tab:conformal_procs} compares this calibration with the double-use, pooled and one-target-per-record procedures.}
\label{tab:conformal}
\begin{tabular}{@{}llclll@{}}
\toprule
& scale & level & split A$\to$B & split B$\to$A & parameter-free \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    open(f"{H}/tab_conformal_r5.tex", "w").write(tex)


def tab_procs():
    rows = []
    stats = {}
    for ds, name in (("physionet", "PhysioNet"), ("ushcn", "USHCN")):
        rs, os_ = runs(ds), old(ds)
        K = int(np.mean([R["K_val_records"]["levy"] for R in rs]) / 2)
        for sig, sname in (("sigma", "$\\sighat$"), ("Dg", "$\\Dg$"), ("sqrt_Dg", "$\\sqrt{\\Dg}$")):
            k = "conf@90"
            du = [O["scores"]["levy"][sig]["conformal_legacy_doubleuse"][k] for O in os_]
            po = [R["scores"]["levy"][sig]["AB"][f"pooled/{k}"] for R in rs]
            hc = [R["scores"]["levy"][sig]["AB"][f"hcp/{k}"] for R in rs]
            sb = [R["scores"]["levy"][sig]["AB"][f"sub/{k}"] for R in rs]
            c3 = lambda xs: "$" + ms([x["coverage"] for x in xs]) + "$ / $" + ms([x["coverage_record"] for x in xs]) + "$ / $" + ms([x["median_width"] for x in xs], 2) + "$"
            c_du = "$" + ms([x["coverage"] for x in du]) + "$ / -- / $" + ms([x["median_width"] for x in du], 2) + "$"
            sdc = np.mean([x["coverage_record_sd"] for x in sb])
            c_sb = "$" + ms([x["coverage_record"] for x in sb]) + "$ ({\\scriptsize sd $" + f"{sdc:.3f}" + "$}) / $" + ms([x["median_width"] for x in sb], 2) + "$"
            rows.append(f"{name} & {sname} & {c_du} & {c3(po)} & {c3(hc)} & {c_sb} \\\\")
            stats[(ds, sig)] = dict(du=du, po=po, hc=hc, sb=sb)
        stats[(ds, "K")] = K
    tex = r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Four ways to calibrate the same $90\%$ conformal interval, five seeds, split A$\to$B. Cells: test coverage pooled over targets / coverage within a test record averaged over records / median width. \emph{Double use}: scale and quantile on the full validation set (the submitted protocol). \emph{Pooled}: scale on half A, quantile over the pooled targets of half B (the first revision), which treats dependent targets as exchangeable. \emph{Record-weighted}: \cref{eq:conformal}, the procedure every conformal number in the paper now uses; \cref{prop:hcp} guarantees its record-averaged coverage. \emph{One per record}: one target drawn uniformly from each record of half B, then standard split conformal on $K_B$ scores, which carries the same guarantee with fewer scores; mean over $200$ draws, with the across-draw standard deviation of the record-averaged coverage. Only the last two carry a finite-sample guarantee.}
\label{tab:conformal_procs}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llllll@{}}
\toprule
& scale & double use & pooled & record-weighted & one per record \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    return tex, stats


UNI = [("levy", "dt_same", "time gap, same variable"), ("levy", "dens_win_neg", "windowed density"),
       ("levy", "U", "$1/\\Lambda_q$"), ("levy", "sigma", "$\\sighat$"), ("levy", "trSigmaV", "$\\tr\\SigV$"),
       ("levy", "Dg", "$\\Dg$"), ("levy", "decomp[Dg,U]", "fitted \\cref{eq:scale_dg}"), ("levy", "sigma_g", "$\\sigg$"),
       ("levy", "k_draw", "$K$-draw spread"), ("levy", "ddu", "DDU density"), ("levy", "laplace", "last-layer Laplace"),
       ("levy", "mc_dropout", "MC dropout"), ("levy", "posthoc", "post-hoc head"),
       ("softmax", "vdisp", "cosine: $D$"), ("softmax", "sqrtDZ", "cosine: $\\sqrt{D/Z}$"), ("b_softmax", "Dg", "cosine: $\\Dg$"),
       ("dotsoftmax", "vdisp", "dot: $D$"), ("b_dotsoftmax", "Dg", "dot: $\\Dg$"),
       ("ensemble", "spread", "deep ensemble"), ("nll", "sigma", "Gaussian-NLL head"), ("betanll", "sigma", "$\\beta$-NLL head"),
       ("tnp", "sigma", "TNP-D")]


def getcard(ds, st, sig):
    if st.startswith("b_"):
        return [rev2(f"rev1b_{ds}_seed{k}")["scores"][st][sig] for k in range(5)]
    return [rev2(f"rev1_{ds}_seed{k}")["scores"][st][sig] for k in range(5)]


def tab_sq():
    rows = []
    rank = {}
    for st, sig, name in UNI:
        cells = []
        for ds in ("physionet", "ushcn"):
            cs = getcard(ds, st, sig)
            a, q = [c["ause_abs_check"] for c in cs], [c["ause_sq"] for c in cs]
            rank.setdefault(ds, []).append((np.mean(q), np.mean(a), name))
            cells += ["$" + ms(a) + "$", "$" + ms(q) + "$"]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    # location-scale diagnostic
    lsr = []
    for ds, name in (("physionet", "PhysioNet"), ("ushcn", "USHCN")):
        for key, fam, mname in (("levy_Dg", "rev1", "L\\'evy $\\Dg$"), ("b_softmax_Dg", "rev1b", "cosine $\\Dg$")):
            L = [rev2(f"{fam}_{ds}_seed{k}")["locscale"][key] for k in range(5)]
            kap = np.array([[b["kappa"] for b in l["bins"]] for l in L]).mean(0)
            q9 = np.array([[b["q90"] for b in l["bins"]] for l in L]).mean(0)
            lsr.append(f"{name} & {mname} & $\\kappa$ & " + " & ".join(f"{x:.2f}" for x in kap) + " \\\\")
            lsr.append(f" & & $q_{{0.9}}$ & " + " & ".join(f"{x:.2f}" for x in q9) + " \\\\")
    tex = r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Absolute-error against squared-error sparsification, five seeds: AUSE on $|y-\mu|$ (the metric of \cref{tab:unified_phys,tab:unified_ushcn}) and on $(y-\mu)^2$, the metric \cref{cor:mse} speaks to, computed by the same function on the same rankings. Spearman correlation is the same for both, since squaring preserves the order of $|y-\mu|$.}
\label{tab:sqause}
\begin{tabular}{@{}lcccc@{}}
\toprule
& \multicolumn{2}{c}{PhysioNet} & \multicolumn{2}{c}{USHCN} \\
signal & AUSE $|e|$ & AUSE $e^2$ & AUSE $|e|$ & AUSE $e^2$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Location--scale check for the projected disagreement. Test queries in deciles of $\Dg$ (lowest first); within each decile the error is divided by its root mean square, and the table gives the mean absolute standardised error $\kappa$ ($\sqrt{2/\pi}\approx0.80$ for a Gaussian) and its $0.9$-quantile $q_{0.9}$ ($1.64$ for a Gaussian), averaged over five seeds. Under the condition that makes $\Dg$ rank absolute error (\S\ref{sec:transfer}) both are constant across deciles.}
\label{tab:locscale}
\begin{tabular}{@{}lll""" + "c" * 10 + r"""@{}}
\toprule
& & & \multicolumn{10}{c}{decile of $\Dg$} \\
& & & 1 & 2 & 3 & 4 & 5 & 6 & 7 & 8 & 9 & 10 \\
\midrule
""" + "\n".join(lsr) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return tex, rank


def main():
    build_injected()
    CAP = {"tab_unified_phys": [("the median width of the split-conformal $90\\%$ interval (C), whose coverage is nominal by construction ($0.90{\\pm}0.01$ on every row; \\cref{tab:conformal}) so that width is the informative number.",
                                  "the median width of the record-level conformal $90\\%$ interval (C) of \\cref{eq:conformal}, whose coverage within a record is guaranteed to be at least nominal (seed means between $0.90$ and $0.92$ on every row; \\cref{tab:conformal}), so that width is the informative number."),
                                 ("the conformal quantile on the other half;", "the record-weighted conformal quantile on the other half;")],
           "tab_unified_ushcn": [],
           "tab_sparsity": [("split-conformal median width at $90\\%$ (nominal coverage on every row)",
                             "record-level conformal median width at $90\\%$ (coverage at least nominal in expectation, \\cref{prop:hcp})")]}
    for f, reps in CAP.items():
        t = open(f"{MK}/build/{f}.tex").read()
        for o_, n_ in reps:
            assert t.count(o_) == 1, (f, o_[:40]); t = t.replace(o_, n_)
        open(f"{H}/{f}_r5.tex", "w").write(t)
    tab_conformal()
    procs, stats = tab_procs()
    sq, rank = tab_sq()
    extra = open(f"{H}/tab_appendix_extra_r5.tex").read()
    marker = "% ---- REV2 tables ----"
    if marker in extra:
        extra = extra[:extra.index(marker)]
    open(f"{H}/tab_appendix_extra_r5.tex", "w").write(extra + marker + "\n" + procs + "\n" + sq)
    json.dump({str(k): v for k, v in stats.items()}, open(os.path.join(_REPO, "results/rev2/procs_stats.json"), "w"), default=float)
    json.dump(rank, open(os.path.join(_REPO, "results/rev2/sq_rank.json"), "w"), default=float)
    shutil.rmtree(MK, ignore_errors=True)
    print("tables written")


if __name__ == "__main__":
    main()
