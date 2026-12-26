"""score_rev1c -- aggregate rev1c_<ds>_rho<r>_seed<k>.json (plus the rho=0 column from
the REV1 Levy JSONs in --rev1-dir and the REV1b control JSONs in --rev1b-dir) into
the K1-K4 criteria of DECLARED_REV1c.md. Writes REV1C_TABLES.md, REV1C_TABLES.tex,
REV1C_CRITERIA.json."""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np


def ms(v, fmt="{:.3f}"):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0: return "--"
    return fmt.format(v[0]) if v.size == 1 else (fmt + "±" + fmt).format(v.mean(), v.std(ddof=1))


def w90(c): return c["conformal_AB"]["conf@90"]["median_width"]


def load_rho0(ds, rev1_dir, rev1b_dir):
    """Per seed: (levy scores, levy mae, lambda median, control scores, control mae) at rho=0."""
    out = {}
    for f in sorted(glob.glob(os.path.join(rev1_dir, f"rev1_{ds}_seed*.json"))):
        if f.endswith("_fast.json"): continue
        R = json.load(open(f)); s = R["seed"]
        fb = os.path.join(rev1b_dir, f"rev1b_{ds}_seed{s}.json")
        if not os.path.exists(fb): continue
        B = json.load(open(fb))
        out[s] = {"levy": R["scores"]["levy"], "levy_mae": R["stream_mae"]["levy"],
                  "lam_med": R["lambda_quantiles_test"]["0.5"], "soft": B["results"]["softmax"]["scores"],
                  "soft_mae": B["softmax_test_mae"], "ctx": None,
                  "cross_soft_Dg_vs_levy": B["results"]["softmax"]["cross"]["soft_projected_vs_levy_err"]["Dg"]["ause"],
                  "cross_levy_Dg_vs_soft": B["results"]["softmax"]["cross"]["levy_signals_vs_this_soft_err"]["Dg"]["ause"]}
    return out


def load_rho(ds, rho, d, fast=False):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"rev1c_{ds}_rho{rho}_seed*{'_fast' if fast else ''}.json"))):
        if f.endswith("_fast.json") != fast: continue
        R = json.load(open(f)); s = R["seed"]
        out[s] = {"levy": R["scores"]["levy"], "levy_mae": R["levy_test_mae"], "lam_med": R["lambda_quantiles_test"]["0.5"],
                  "soft": R["scores"]["softmax"], "soft_mae": R["softmax_test_mae"], "ctx": R["context_size_test"]["mean"],
                  "cross_soft_Dg_vs_levy": R["cross_model"]["softmax_signals_vs_levy_err"]["Dg"]["ause"],
                  "cross_levy_Dg_vs_soft": R["cross_model"]["levy_signals_vs_softmax_err"]["Dg"]["ause"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--rev1-dir", default="rev1_json")
    ap.add_argument("--rev1b-dir", default="rev1b_json")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    md, tex, crit = ["# REV1c tables (context thinning sweep)\n"], [], {}
    rhos = [0.0, 0.3, 0.5, 0.7]
    for ds in ("physionet", "ushcn", "synth"):
        per = {0.0: load_rho0(ds, args.rev1_dir, args.rev1b_dir)} if not args.fast else {}
        for r in (0.3, 0.5, 0.7):
            per[r] = load_rho(ds, r, args.dir, args.fast)
        per = {r: v for r, v in per.items() if v}
        if not per or all(r == 0.0 for r in per): continue
        md.append(f"### {ds}\n")
        md.append("| ρ | seeds | ctx/record | median Λ (Lévy) | MAE Lévy | MAE ctrl/Lévy | Lévy D_g AUSE | ctrl D_g AUSE | Δ=ctrl−Lévy (Lévy ahead) | Lévy D_g w@90 | ctrl D_g w@90 (Lévy narrower) | Lévy σ̂_g AUSE (σ̂_g<D_g) | b/a decomp | 1/Λ ρ_S | ctrl D_g vs Lévy err | Lévy D_g vs ctrl err |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        tex.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{'PhysioNet' if ds=='physionet' else ds.upper()}}}}}\\\\")
        rows = {}
        for r in sorted(per):
            P = per[r]; seeds = sorted(P)
            lD = [P[s]["levy"]["Dg"]["ause"] for s in seeds]; sD = [P[s]["soft"]["Dg"]["ause"] for s in seeds]
            lW = [w90(P[s]["levy"]["Dg"]) for s in seeds]; sW = [w90(P[s]["soft"]["Dg"]) for s in seeds]
            lSg = [P[s]["levy"]["sigma_g"]["ause"] for s in seeds]
            ba = [P[s]["levy"]["decomp[Dg,U]"]["fit"]["b"] / max(P[s]["levy"]["decomp[Dg,U]"]["fit"]["a"], 1e-12) for s in seeds]
            uS = [P[s]["levy"]["U"]["spearman"] for s in seeds]
            ahead = sum(l < c for l, c in zip(lD, sD)); narrower = sum(l < c for l, c in zip(lW, sW)); sg = sum(g < d for g, d in zip(lSg, lD))
            delta = float(np.mean(np.array(sD) - np.array(lD))); dW = float(np.mean(np.array(sW) - np.array(lW)))
            ctx = ms([P[s]["ctx"] for s in seeds if P[s]["ctx"] is not None], "{:.0f}")
            rows[r] = dict(delta=delta, ahead=ahead, n=len(seeds), dW=dW, narrower=narrower, sg=sg, ba=float(np.mean(ba)), uS=float(np.mean(uS)),
                           lD=float(np.mean(lD)), sD=float(np.mean(sD)), mae_ratio=float(np.mean([P[s]["soft_mae"] / P[s]["levy_mae"] for s in seeds])),
                           lam=float(np.mean([P[s]["lam_med"] for s in seeds])))
            md.append(f"| {r} | {len(seeds)} | {ctx} | {ms([P[s]['lam_med'] for s in seeds], '{:.0f}')} | {ms([P[s]['levy_mae'] for s in seeds])} | "
                      f"{ms([P[s]['soft_mae']/P[s]['levy_mae'] for s in seeds])} | {ms(lD)} | {ms(sD)} | {delta:+.3f} ({ahead}/{len(seeds)}) | {ms(lW, '{:.2f}')} | "
                      f"{ms(sW, '{:.2f}')} ({narrower}/{len(seeds)}) | {ms(lSg)} ({sg}/{len(seeds)}) | {ms(ba, '{:.2f}')} | {ms(uS, '{:.2f}')} | "
                      f"{ms([P[s]['cross_soft_Dg_vs_levy'] for s in seeds])} | {ms([P[s]['cross_levy_Dg_vs_soft'] for s in seeds])} |")
            tex.append(f"{r:.1f} & {ctx} & {ms([P[s]['lam_med'] for s in seeds], '{:.0f}')} & {ms([P[s]['soft_mae']/P[s]['levy_mae'] for s in seeds], '{:.3f}')} & "
                       f"${ms(lD)}$ & ${ms(sD)}$ & ${delta:+.3f}$ ({ahead}/{len(seeds)}) & ${ms(lW, '{:.2f}')}$ & ${ms(sW, '{:.2f}')}$ ({narrower}/{len(seeds)}) & ${ms(uS, '{:.2f}')}$ \\\\")
        md.append("")
        c = {}
        if 0.0 in rows and 0.7 in rows:
            k1 = rows[0.7]["delta"] > rows[0.0]["delta"] and rows[0.7]["ahead"] >= 4
            c["K1_delta_by_rho"] = {str(r): round(rows[r]["delta"], 4) for r in rows}
            c["K1_levy_ahead_by_rho"] = {str(r): f"{rows[r]['ahead']}/{rows[r]['n']}" for r in rows}
            c["K1_width_delta_by_rho"] = {str(r): round(rows[r]["dW"], 4) for r in rows}
            c["K1_levy_narrower_by_rho"] = {str(r): f"{rows[r]['narrower']}/{rows[r]['n']}" for r in rows}
            c["K1_verdict"] = "the operator's edge grows with sparsity" if k1 else "the edge does not scale with sparsity on this dataset"
        c["K2_mae_ratio_by_rho"] = {str(r): round(rows[r]["mae_ratio"], 4) for r in rows}
        c["K3_b_over_a_by_rho"] = {str(r): round(rows[r]["ba"], 4) for r in rows}
        c["K3_sigma_g_beats_Dg_by_rho"] = {str(r): f"{rows[r]['sg']}/{rows[r]['n']}" for r in rows}
        c["K4_U_spearman_by_rho"] = {str(r): round(rows[r]["uS"], 3) for r in rows}
        c["median_lambda_by_rho"] = {str(r): round(rows[r]["lam"], 1) for r in rows}
        crit[ds] = c
        md.append("```json\n" + json.dumps(c, indent=1) + "\n```\n")
    suffix = "_fast" if args.fast else ""
    open(os.path.join(args.dir, f"REV1C_TABLES{suffix}.md"), "w").write("\n".join(md))
    open(os.path.join(args.dir, f"REV1C_TABLES{suffix}.tex"), "w").write("\n".join(tex))
    json.dump(crit, open(os.path.join(args.dir, f"REV1C_CRITERIA{suffix}.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
