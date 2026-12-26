"""score_rev1 -- aggregate rev1_<dataset>_seed<k>.json files into the tables of
DECLARED_REV1.md (mean +- std over seeds), and evaluate the declared criteria.

    python score_rev1.py                 # reads ./rev1_*_seed*.json (skips *_fast)
    python score_rev1.py --fast          # reads the synthetic smoke outputs
    python score_rev1.py --dir results/  # another folder

Writes REV1_TABLES.md (all tables, markdown) and REV1_TABLES.tex (LaTeX
fragments for the paper), plus REV1_CRITERIA.json with the scored criteria.
Refuses to mix runs with different constant fingerprints.
"""
from __future__ import annotations
import argparse, glob, json, os, re
import numpy as np

STREAM_LABEL = {"levy": "L\\'evy model", "softmax": "softmax control (cosine)", "dotsoftmax": "softmax control (dot-product)",
                "nll": "Gaussian-NLL head", "betanll": "$\\beta$-NLL head", "ensemble": "deep ensemble (5x)", "tnp": "TNP-D"}
SIGNAL_LABEL = {
    "sigma": "$\\hat\\sigma$ (combined)", "trSigmaV": "$\\mathrm{tr}\\Sigma_V$ (disagreement)", "sqrt_trSigmaV": "$\\sqrt{\\mathrm{tr}\\Sigma_V}$",
    "U": "$1/\\Lambda$ (evidence only)", "sqrt_U": "$\\sqrt{1/\\Lambda}$", "Dg": "$D_g$ (projected disagreement)", "sqrt_Dg": "$\\sqrt{D_g}$",
    "sigma_g": "$\\hat\\sigma_g$ (projected)", "k_draw": "$K$-draw spread (K=8)", "mc_dropout": "MC dropout (20)",
    "ddu": "DDU feature density", "posthoc": "post-hoc variance head", "laplace": "last-layer Laplace",
    "dt_same": "time gap, same var.", "dt_any": "time gap, any var.", "cnt_same_neg": "same-var count", "dens_win_neg": "windowed density",
    "decomp[Dg,U]": "decomposition scale $aD_g+b/\\Lambda+c$", "decomp[trSigmaV,U]": "decomposition scale $a\\,\\mathrm{tr}\\Sigma_V+b/\\Lambda+c$",
    "partition": "$1/Z$ (partition)", "entropy": "attention entropy", "vdisp": "value dispersion $D$", "sqrt_vdisp": "$\\sqrt{D}$",
    "kish": "$1/\\mathrm{ESS}_{\\mathrm{Kish}}$", "sqrtDZ": "$\\sqrt{D/Z}$ (transplanted rule)", "sqrtDkish": "$\\sqrt{D\\sum\\alpha^2}$ (Kish s.e.)",
    "spread": "member spread"}
PASSES = {"mc_dropout": "20", "k_draw": "1+8", "spread": "5", "dt_same": "0", "dt_any": "0", "cnt_same_neg": "0", "dens_win_neg": "0"}
ORDER = [("levy", ["dt_same", "dt_any", "cnt_same_neg", "dens_win_neg", "U", "sqrt_U", "sigma", "sigma_g", "k_draw", "trSigmaV", "sqrt_trSigmaV",
                   "Dg", "sqrt_Dg", "decomp[Dg,U]", "decomp[trSigmaV,U]", "ddu", "laplace", "mc_dropout", "posthoc"]),
         ("softmax", ["partition", "entropy", "kish", "vdisp", "sqrt_vdisp", "sqrtDkish", "sqrtDZ"]),
         ("dotsoftmax", ["partition", "entropy", "kish", "vdisp", "sqrt_vdisp", "sqrtDkish", "sqrtDZ"]),
         ("ensemble", ["spread"]), ("nll", ["sigma"]), ("betanll", ["sigma"]), ("tnp", ["sigma"])]


def ms(vals, fmt="{:.3f}"):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return "--"
    if v.size == 1:
        return fmt.format(v[0])
    return (fmt + "$\\pm$" + fmt).format(v.mean(), v.std(ddof=1))


def ms_md(vals, fmt="{:.3f}"):
    return ms(vals, fmt).replace("$\\pm$", " ± ")


def load(dirname, fast):
    files = sorted(glob.glob(os.path.join(dirname, "rev1_*_seed*.json")))
    files = [f for f in files if (f.endswith("_fast.json") == fast)]
    runs = {}
    for f in files:
        R = json.load(open(f))
        runs.setdefault(R["dataset"], []).append(R)
    fps = {R["fingerprint"] for rs in runs.values() for R in rs}
    if len(fps) > 1:
        raise SystemExit(f"refusing to mix fingerprints: {fps}")
    return runs


def get(R, stream, sig, *path):
    try:
        x = R["scores"][stream][sig]
        for p in path:
            x = x[p]
        return x
    except KeyError:
        return None


def main_table(runs_ds, ds):
    md = [f"### Unified table, {ds} interpolation (5 seeds unless noted; mean ± std)\n",
          "| Stream | Signal | Passes | ΔMAE % | Spearman ↑ | AUSE ↓ | CRPS ↓ | Gauss cov@90 | Conf. cov@90 (A/B) | Conf. med. width@90 | IS@90 ↓ |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    tex = ["\\begin{tabular}{@{}llcccccccc@{}}", "\\toprule",
           "Stream & Signal & Passes & $\\Delta$MAE & Spearman$\\uparrow$ & AUSE$\\downarrow$ & CRPS$\\downarrow$ & cov@90 (G) & cov@90 (C) & width@90 (C) \\\\", "\\midrule"]
    base_mae = [R["stream_mae"]["levy"] for R in runs_ds]
    for stream, sigs in ORDER:
        for sig in sigs:
            rows = [R for R in runs_ds if get(R, stream, sig) is not None]
            if not rows:
                continue
            dm = [(R["stream_mae"][stream] - b) / b * 100 for R, b in zip(rows, [R["stream_mae"]["levy"] for R in rows])]
            dmae = "--" if stream == "levy" else ms_md(dm, "{:+.1f}")
            sp = ms_md([get(R, stream, sig, "spearman") for R in rows]); au = ms_md([get(R, stream, sig, "ause") for R in rows])
            cr = ms_md([get(R, stream, sig, "crps") for R in rows]); cg = ms_md([get(R, stream, sig, "gauss@90", "coverage") for R in rows])
            cc = ms_md([get(R, stream, sig, "conformal_AB", "conf@90", "coverage") for R in rows])
            cw = ms_md([get(R, stream, sig, "conformal_AB", "conf@90", "median_width") for R in rows])
            isc = ms_md([get(R, stream, sig, "conformal_AB", "conf@90", "interval_score") for R in rows])
            lab = "predictive $\\sigma$ (own head)" if stream in ("nll", "betanll", "tnp") else SIGNAL_LABEL.get(sig, sig)
            passes = PASSES.get(sig, "1")
            md.append(f"| {stream} | {lab} | {passes} | {dmae} | {sp} | {au} | {cr} | {cg} | {cc} | {cw} | {isc} |")
            tx = lambda v: v.replace(" ± ", "$\\pm$")
            tex.append(" & ".join([STREAM_LABEL.get(stream, stream), lab, passes, tx(dmae), tx(sp), tx(au), tx(cr), tx(cg), tx(cc), tx(cw)]) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    md.append(f"\nLévy base MAE: {ms_md(base_mae, '{:.4f}')}; seeds: {len(runs_ds)}.\n")
    return "\n".join(md), "\n".join(tex)


def conformal_table(runs_ds, ds):
    md = [f"### R1 conformal wrapper on the $\\hat\\sigma$ scale, {ds} (test coverage / median width)\n",
          "| Level | submitted protocol (double use) | split A→B | split B→A | parameter-free (|y−μ|/σ̂) |", "|---|---|---|---|---|"]
    for lvl in ("80", "90", "95"):
        k = f"conf@{lvl}"
        leg = [get(R, "levy", "sigma", "conformal_legacy_doubleuse", k) for R in runs_ds]
        ab = [get(R, "levy", "sigma", "conformal_AB", k) for R in runs_ds]
        ba = [get(R, "levy", "sigma", "conformal_BA", k) for R in runs_ds]
        pf = [get(R, "levy", "sigma", "conformal_AB", k + "_paramfree") for R in runs_ds]
        cell = lambda xs: f"{ms_md([x['coverage'] for x in xs if x], '{:.3f}')} / {ms_md([x['median_width'] for x in xs if x], '{:.2f}')}"
        md.append(f"| {lvl}% | {cell(leg)} | {cell(ab)} | {cell(ba)} | {cell(pf)} |")
    return "\n".join(md) + "\n"


def cross_table(runs_ds, ds):
    md = [f"### R3 cross-model scoring, {ds} (test; Spearman / AUSE)\n",
          "| Signal | model read | vs Lévy errors | vs cosine-softmax errors | vs dot-softmax errors |", "|---|---|---|---|---|"]
    def cell(key, sig):
        xs = [R["cross_model"].get(key, {}).get(sig) for R in runs_ds]
        xs = [x for x in xs if x]
        return f"{ms_md([x['spearman'] for x in xs])} / {ms_md([x['ause'] for x in xs])}" if xs else "--"
    for sig in ("sigma", "trSigmaV", "U", "Dg", "sigma_g"):
        md.append(f"| {SIGNAL_LABEL[sig]} | Lévy | {cell('levy_signals_vs_own_err', sig)} | {cell('levy_signals_vs_softmax_err', sig)} | {cell('levy_signals_vs_dot_err', sig)} |")
    for sig in ("sqrtDZ", "sqrtDkish", "vdisp", "partition", "kish", "entropy"):
        md.append(f"| {SIGNAL_LABEL[sig]} | cosine softmax | {cell('softmax_signals_vs_levy_err', sig)} | {cell('softmax_signals_vs_own_err', sig)} | -- |")
    for sig in ("sqrtDZ", "sqrtDkish", "vdisp", "partition", "kish", "entropy"):
        md.append(f"| {SIGNAL_LABEL[sig]} | dot softmax | {cell('dot_signals_vs_levy_err', sig)} | -- | {cell('dot_signals_vs_own_err', sig)} |")
    md.append(f"\nerror correlation Lévy–cosine: {ms_md([R['cross_model']['err_corr_levy_softmax'] for R in runs_ds])}; "
              f"Lévy–dot: {ms_md([R['cross_model'].get('err_corr_levy_dot', np.nan) for R in runs_ds])}\n")
    return "\n".join(md)


def dilution_table(runs_ds, ds):
    md = [f"### R4 rank-dilution ingredients, {ds} (test)\n",
          "| pair | s_x | s_z | r_x | r_z | ρ_xz | lemma: corr(comb) | actual corr(comb) | corr(D) | lemma predicts dilution | Spearman D / U / √(DU) | observed dilution |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for pair in ("levy[trSigmaV,U]", "levy[Dg,U]", "softmax[vdisp,partition]", "dotsoftmax[vdisp,partition]"):
        xs = [R["dilution"][pair] for R in runs_ds]
        n_pred = sum(x["lemma_predicts_dilution"] for x in xs); n_obs = sum(x["observed_dilution"] for x in xs)
        agree = sum(x["lemma_predicts_dilution"] == x["observed_dilution"] for x in xs)
        md.append(f"| {pair} | {ms_md([x['s_x'] for x in xs])} | {ms_md([x['s_z'] for x in xs])} | {ms_md([x['r_x'] for x in xs])} | {ms_md([x['r_z'] for x in xs])} | {ms_md([x['rho_xz'] for x in xs])} | "
                  f"{ms_md([x['pred_corr_combined'] for x in xs])} | {ms_md([x['actual_corr_combined'] for x in xs])} | {ms_md([x['r_x'] for x in xs])} | {n_pred}/{len(xs)} | "
                  f"{ms_md([x['spearman_D'] for x in xs])} / {ms_md([x['spearman_U'] for x in xs])} / {ms_md([x['spearman_sqrtDU'] for x in xs])} | {n_obs}/{len(xs)} (agree {agree}/{len(xs)}) |")
    return "\n".join(md) + "\n"


def thinning_table(runs_ds, ds):
    md = [f"### R6 thinning identity, {ds} (test; ratio E[Λ^π]/(πΛ), and how trΣ_V and σ̂√π move)\n",
          "| π | mean ratio Λ | median | q05–q95 | mean ratio trΣ_V | mean ratio σ̂·√π |", "|---|---|---|---|---|---|"]
    pis = list(runs_ds[0]["thinning"].keys())
    for pi in pis:
        xs = [R["thinning"][pi] for R in runs_ds]
        md.append(f"| {pi} | {ms_md([x['mean_ratio_Lambda'] for x in xs], '{:.4f}')} | {ms_md([x['median_ratio_Lambda'] for x in xs], '{:.4f}')} | "
                  f"{ms_md([x['q05_ratio_Lambda'] for x in xs], '{:.3f}')}–{ms_md([x['q95_ratio_Lambda'] for x in xs], '{:.3f}')} | "
                  f"{ms_md([x['mean_ratio_trS'] for x in xs], '{:.3f}')} | {ms_md([x['mean_ratio_sigma_sqrtpi'] for x in xs], '{:.3f}')} |")
    return "\n".join(md) + "\n"


def reliability_table(runs_ds, ds):
    md = [f"### A1 reliability, {ds} (test): squared error against the projected disagreement\n",
          "| disagreement | slope of err² on D | corr(residual, 1/Λ) | Spearman(residual, 1/Λ) | decile 1 → 10: mean err² |", "|---|---|---|---|---|"]
    for key in ("levy[Dg]", "levy[trSigmaV]"):
        xs = [R["reliability"][key] for R in runs_ds]
        dec = np.array([[b["mean_err2"] for b in x["bins"]] for x in xs if len(x["bins"]) == 10])
        decs = " → ".join(f"{v:.3f}" for v in dec.mean(0)) if dec.size else "--"
        md.append(f"| {key} | {ms_md([x['slope_err2_on_Dg'] for x in xs])} | {ms_md([x['corr_resid_U'] for x in xs])} | {ms_md([x['spearman_resid_U'] for x in xs])} | {decs} |")
    return "\n".join(md) + "\n"


def criteria(runs):
    """The pre-declared decision rules of DECLARED_REV1.md, scored mechanically."""
    out = {}
    for ds, rs in runs.items():
        c = {}
        # R3: Levy sigma vs the transplanted softmax rule, own errors, both criteria (AUSE and CRPS), per seed
        w_ause = sum(get(R, "levy", "sigma", "ause") <= get(R, "softmax", "sqrtDZ", "ause") for R in rs)
        w_crps = sum(get(R, "levy", "sigma", "crps") <= get(R, "softmax", "sqrtDZ", "crps") for R in rs)
        # cross-model: on the softmax control's errors, is the Levy sigma a better ranker than the control's own sqrtDZ?
        w_cross = sum(R["cross_model"]["levy_signals_vs_softmax_err"]["sigma"]["ause"] <= R["cross_model"]["softmax_signals_vs_own_err"]["sqrtDZ"]["ause"] for R in rs)
        # disagreement rows likewise
        w_ause_D = sum(get(R, "levy", "trSigmaV", "ause") <= get(R, "softmax", "vdisp", "ause") for R in rs)
        c["R3_levy_sigma_vs_transplant"] = {"ause_wins": f"{w_ause}/{len(rs)}", "crps_wins": f"{w_crps}/{len(rs)}",
                                           "crossmodel_ause_wins": f"{w_cross}/{len(rs)}", "trS_vs_vdisp_ause_wins": f"{w_ause_D}/{len(rs)}",
                                           "verdict": "operator ahead" if (w_ause >= 3 and w_crps >= 3) else "design principle transfers; operator = exact + sampleable"}
        # R5: decomposition scale vs sigma-hat scale: CRPS and conformal width@90 (A/B), per seed
        for dname in ("decomp[Dg,U]", "decomp[trSigmaV,U]"):
            wc = sum(get(R, "levy", dname, "crps") < get(R, "levy", "sigma", "crps") for R in rs)
            ww = sum(get(R, "levy", dname, "conformal_AB", "conf@90", "median_width") < get(R, "levy", "sigma", "conformal_AB", "conf@90", "median_width") for R in rs)
            c[f"R5_{dname}_vs_sigma"] = {"crps_wins": f"{wc}/{len(rs)}", "width90_wins": f"{ww}/{len(rs)}",
                                         "clear_win_this_dataset": bool(wc >= 4 and ww >= 4)}
        # projected disagreement vs trace
        wg = sum(get(R, "levy", "Dg", "ause") < get(R, "levy", "trSigmaV", "ause") for R in rs)
        c["R5_Dg_vs_trSigmaV_ause_wins"] = f"{wg}/{len(rs)}"
        # R2: does disagreement beat sigma on ranking, and sigma beat disagreement on calibration? (the regime statement)
        c["R2_trS_beats_sigma_ause"] = f"{sum(get(R,'levy','trSigmaV','ause') < get(R,'levy','sigma','ause') for R in rs)}/{len(rs)}"
        c["R2_sigma_beats_sqrt_trS_crps"] = f"{sum(get(R,'levy','sigma','crps') < get(R,'levy','sqrt_trSigmaV','crps') for R in rs)}/{len(rs)}"
        # R1: conformal coverage at nominal (A/B) within 1 pt on every seed
        cov = [get(R, "levy", "sigma", "conformal_AB", "conf@90", "coverage") for R in rs]
        c["R1_conf90_AB_coverage"] = {"per_seed": [round(x, 4) for x in cov], "all_within_1pt": bool(all(abs(x - 0.9) < 0.01 for x in cov))}
        # R6: thinning identity within 1% (mean ratio) at every pi
        c["R6_thinning_within_1pct"] = bool(all(abs(R["thinning"][pi]["mean_ratio_Lambda"] - 1) < 0.01 for R in rs for pi in R["thinning"]))
        # R4: lemma agreement count
        c["R4_lemma_agreement"] = {pair: f"{sum(R['dilution'][pair]['lemma_predicts_dilution'] == R['dilution'][pair]['observed_dilution'] for R in rs)}/{len(rs)}"
                                   for pair in rs[0]["dilution"]}
        out[ds] = c
    # R5 overall: clear win requires both datasets
    if len(out) >= 2:
        for dname in ("decomp[Dg,U]", "decomp[trSigmaV,U]"):
            out[f"R5_{dname}_adopt"] = all(out[ds][f"R5_{dname}_vs_sigma"]["clear_win_this_dataset"] for ds in runs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    runs = load(args.dir, args.fast)
    if not runs:
        raise SystemExit("no rev1_*_seed*.json found")
    md, tex = ["# REV1 tables\n"], ["% REV1 LaTeX fragments (auto-generated by score_rev1.py)\n"]
    for ds, rs in runs.items():
        rs = sorted(rs, key=lambda R: R["seed"])
        m, t = main_table(rs, ds)
        md += [m, conformal_table(rs, ds), cross_table(rs, ds), dilution_table(rs, ds), thinning_table(rs, ds), reliability_table(rs, ds)]
        tex += [f"% ---- {ds} ----", t, ""]
    crit = criteria(runs)
    md.append("## Declared criteria (scored mechanically)\n\n```json\n" + json.dumps(crit, indent=1) + "\n```\n")
    suffix = "_fast" if args.fast else ""
    open(os.path.join(args.dir, f"REV1_TABLES{suffix}.md"), "w").write("\n".join(md))
    open(os.path.join(args.dir, f"REV1_TABLES{suffix}.tex"), "w").write("\n".join(tex))
    json.dump(crit, open(os.path.join(args.dir, f"REV1_CRITERIA{suffix}.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
