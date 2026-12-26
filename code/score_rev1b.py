"""score_rev1b -- aggregate rev1b_<dataset>_seed<k>.json (+ the REV1 Levy scores
from rev1_<dataset>_seed<k>.json in --rev1-dir) into the K1-K3 criteria of
DECLARED_REV1b.md. Writes REV1B_TABLES.md and REV1B_CRITERIA.json."""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np


def ms(v, fmt="{:.3f}"):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0: return "--"
    return fmt.format(v[0]) if v.size == 1 else (fmt + " ± " + fmt).format(v.mean(), v.std(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--rev1-dir", default=".")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    md, crit = ["# REV1b tables (projected disagreement on the softmax controls)\n"], {}
    for ds in ("physionet", "ushcn", "synth"):
        files = sorted(glob.glob(os.path.join(args.dir, f"rev1b_{ds}_seed*{'_fast' if args.fast else ''}.json")))
        files = [f for f in files if f.endswith("_fast.json") == args.fast]
        if not files: continue
        rb = [json.load(open(f)) for f in files]
        r1 = {}
        for R in rb:
            f1 = os.path.join(args.rev1_dir, f"rev1_{ds}_seed{R['seed']}{'_fast' if args.fast else ''}.json")
            if os.path.exists(f1): r1[R["seed"]] = json.load(open(f1))
        md.append(f"### {ds} ({len(rb)} seeds; own errors unless stated)\n")
        md.append("| model | signal | Spearman | AUSE | CRPS | conf. width@90 (A/B) | conf. cov@90 |")
        md.append("|---|---|---|---|---|---|---|")
        rows = []
        if r1:
            for sig in ("sigma", "trSigmaV", "Dg", "sigma_g"):
                sc = [r1[R["seed"]]["scores"]["levy"][sig] for R in rb if R["seed"] in r1]
                rows.append(("Lévy (REV1)", sig, sc))
        for kind in ("softmax", "dotsoftmax"):
            for sig in ("sqrtDZ", "vdisp", "Dg", "sigma_g", "sigma_g_kish"):
                rows.append((kind, sig, [R["results"][kind]["scores"][sig] for R in rb]))
        for model, sig, sc in rows:
            md.append(f"| {model} | {sig} | {ms([s['spearman'] for s in sc])} | {ms([s['ause'] for s in sc])} | {ms([s['crps'] for s in sc])} | "
                      f"{ms([s['conformal_AB']['conf@90']['median_width'] for s in sc])} | {ms([s['conformal_AB']['conf@90']['coverage'] for s in sc])} |")
        md.append("")
        # cross-model
        md.append("| cross-model (Spearman / AUSE) | vs Lévy errors | vs this softmax's errors |")
        md.append("|---|---|---|")
        for kind in ("softmax", "dotsoftmax"):
            for sig in ("Dg", "sigma_g", "sqrtDZ", "vdisp"):
                xs = [R["results"][kind]["cross"].get("soft_projected_vs_levy_err", {}).get(sig) for R in rb]
                xs = [x for x in xs if x]
                own = [R["results"][kind]["scores"][sig] for R in rb]
                md.append(f"| {kind} {sig} | {ms([x['spearman'] for x in xs])} / {ms([x['ause'] for x in xs])} | {ms([s['spearman'] for s in own])} / {ms([s['ause'] for s in own])} |")
            for sig in ("Dg", "sigma_g", "trSigmaV"):
                xs = [R["results"][kind]["cross"].get("levy_signals_vs_this_soft_err", {}).get(sig) for R in rb]
                xs = [x for x in xs if x]
                lv = [R["results"][kind]["cross"].get("levy_signals_vs_levy_err", {}).get(sig) for R in rb]
                lv = [x for x in lv if x]
                md.append(f"| Lévy {sig} (vs {kind}) | {ms([x['spearman'] for x in lv])} / {ms([x['ause'] for x in lv])} | {ms([x['spearman'] for x in xs])} / {ms([x['ause'] for x in xs])} |")
        md.append("")
        # criteria
        c = {}
        if r1:
            pairs = [(R, r1[R["seed"]]) for R in rb if R["seed"] in r1]
            n = len(pairs)
            k1 = sum(R["results"]["softmax"]["scores"]["Dg"]["ause"] <= r["scores"]["levy"]["Dg"]["ause"] for R, r in pairs)
            k1w = sum(R["results"]["softmax"]["scores"]["Dg"]["conformal_AB"]["conf@90"]["median_width"] <= r["scores"]["levy"]["Dg"]["conformal_AB"]["conf@90"]["median_width"] for R, r in pairs)
            k3 = sum(R["results"]["dotsoftmax"]["scores"]["Dg"]["ause"] <= r["scores"]["levy"]["Dg"]["ause"] for R, r in pairs)
            # K2: transfer margins on the same test queries
            k2 = sum(R["results"]["softmax"]["cross"]["soft_projected_vs_levy_err"]["Dg"]["ause"] >= R["results"]["softmax"]["cross"]["levy_signals_vs_this_soft_err"]["Dg"]["ause"] for R, r in pairs)
            c = {"K1_soft_Dg_le_levy_Dg_ause": f"{k1}/{n}", "K1_soft_Dg_le_levy_Dg_width90": f"{k1w}/{n}",
                 "K1_verdict": "projection transfers to the cosine control" if k1 >= 3 else "projection does not transfer; the operator's field/intensity structure is required",
                 "K2_levy_Dg_ranks_soft_err_better_than_soft_Dg_ranks_levy_err": f"{k2}/{n}",
                 "K3_dot_Dg_le_levy_Dg_ause": f"{k3}/{n}",
                 "K3_verdict": "bounded kernel not essential once projected" if k3 >= 3 else "bounded kernel essential even with the projection",
                 "softmax_mae_vs_levy": ms([R["softmax_test_mae"] / r["stream_mae"]["levy"] for R, r in pairs])}
        crit[ds] = c
        md.append("```json\n" + json.dumps(c, indent=1) + "\n```\n")
    suffix = "_fast" if args.fast else ""
    open(os.path.join(args.dir, f"REV1B_TABLES{suffix}.md"), "w").write("\n".join(md))
    json.dump(crit, open(os.path.join(args.dir, f"REV1B_CRITERIA{suffix}.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
