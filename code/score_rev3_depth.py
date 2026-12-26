"""score_rev3_depth -- criteria K1-K5 of DECLARED_REV3_DEPTH.md and the paper table.

    python score_rev3_depth.py --dir out --rev1-dir rev1/results --rev1b-dir rev1/results_b [--rev2-dir rev2_out] [--fast]

A0 (the paper's model) comes from the REV1 JSONs, C0 (its cosine control) from the REV1b JSONs.
Conformal widths: the record-level (HCP) width is used wherever both sides carry it (rev3 JSONs
always do; A0/C0 need the rev2_out rescoring JSONs via --rev2-dir). Otherwise the pooled width is
compared on both sides, and the table says so. Refuses to mix rev3 fingerprints.
Writes REV3_TABLES.md, REV3_TABLES.tex, REV3_CRITERIA.json into --dir.
"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np

ARMS = ["A0", "A1", "A2", "C0", "C1", "K5"]
LABEL = {"A0": "dot-softmax $\\times3$ + L\\'evy decode (the paper)", "A1": "L\\'evy $\\times3$ + L\\'evy decode",
         "A2": "dot-softmax $\\times2$, L\\'evy, + L\\'evy decode", "C0": "dot-softmax $\\times3$ + cosine decode (the paper's control)",
         "C1": "cosine $\\times3$ + cosine decode", "K5": "A0 with grid $32\\times16$"}


def ms(v, fmt="{:.3f}"):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0: return "--"
    if v.size == 1: return fmt.format(v[0])
    return (fmt + "$\\pm$" + fmt).format(v.mean(), v.std(ddof=1))


def load_rev3(d, fast):
    runs = {}
    fps = set()
    for f in sorted(glob.glob(os.path.join(d, "rev3_*_seed*.json"))):
        if f.endswith("_fast.json") != fast: continue
        R = json.load(open(f)); fps.add(R["fingerprint"])
        runs.setdefault(R["dataset"], {}).setdefault(R["arm"], {})[R["seed"]] = R
    if len(fps) > 1: raise SystemExit(f"refusing to mix rev3 fingerprints: {fps}")
    return runs, (fps.pop() if fps else None)


def load_ref(rev1_dir, rev1b_dir, rev2_dir, fast):
    """-> ref[dataset][arm][seed] = {mae, Dg_ause, Dg_rho, width_pooled, width_hcp, thinning}"""
    ref = {}
    sfx = "_fast.json" if fast else ".json"
    for f in sorted(glob.glob(os.path.join(rev1_dir, "rev1_*_seed*" + sfx))):
        if (not fast) and f.endswith("_fast.json"): continue
        R = json.load(open(f)); c = R["scores"]["levy"]
        ref.setdefault(R["dataset"], {}).setdefault("A0", {})[R["seed"]] = {
            "mae": R["stream_mae"]["levy"], "Dg_ause": c["Dg"]["ause"], "Dg_rho": c["Dg"]["spearman"],
            "width_pooled": c["Dg"]["conformal_AB"]["conf@90"]["median_width"], "width_hcp": None,
            "thinning": {pi: v["mean_ratio_Lambda"] for pi, v in R["thinning"].items()}}
    for f in sorted(glob.glob(os.path.join(rev1b_dir, "rev1b_*_seed*" + sfx))):
        if (not fast) and f.endswith("_fast.json"): continue
        R = json.load(open(f)); c = R["results"]["softmax"]["scores"]
        ref.setdefault(R["dataset"], {}).setdefault("C0", {})[R["seed"]] = {
            "mae": R["softmax_test_mae"], "Dg_ause": c["Dg"]["ause"], "Dg_rho": c["Dg"]["spearman"],
            "width_pooled": c["Dg"]["conformal_AB"]["conf@90"]["median_width"], "width_hcp": None}
    if rev2_dir:
        for f in sorted(glob.glob(os.path.join(rev2_dir, "*_rev2.json"))):
            R = json.load(open(f)); ds, seed = R["dataset"], R["seed"]
            if R["family"] == "rev1" and ds in ref and seed in ref[ds].get("A0", {}):
                ref[ds]["A0"][seed]["width_hcp"] = R["scores"]["levy"]["Dg"]["AB"]["hcp/conf@90"]["median_width"]
            if R["family"] == "rev1b" and ds in ref and seed in ref[ds].get("C0", {}):
                ref[ds]["C0"][seed]["width_hcp"] = R["scores"]["b_softmax"]["Dg"]["AB"]["hcp/conf@90"]["median_width"]
    return ref


def row_of(R):
    c = R["scores"]["Dg"]
    return {"mae": R["test_mae"], "Dg_ause": c["ause"], "Dg_rho": c["spearman"],
            "width_pooled": c["conformal_AB"]["conf@90"]["median_width"],
            "width_hcp": c["conformal_hcp"]["AB"]["conf@90"]["median_width"],
            "cov_rec_hcp": c["conformal_hcp"]["AB"]["conf@90"]["coverage_record"],
            "crps": c["crps"], "params": R["n_params"], "fwd_s": R["forward_seconds_test"]}


def per_seed(a, b, key, fn):
    seeds = sorted(set(a) & set(b))
    return seeds, [fn(a[s][key], b[s][key]) for s in seeds]


def main():
    _REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(_REPO, "results", "rev3"))
    ap.add_argument("--rev1-dir", default=os.path.join(_REPO, "results", "rev1"))
    ap.add_argument("--rev1b-dir", default=os.path.join(_REPO, "results", "rev1b"))
    ap.add_argument("--rev2-dir", default=os.path.join(_REPO, "results", "rev2"))
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    runs, fp = load_rev3(a.dir, a.fast)
    ref = load_ref(a.rev1_dir, a.rev1b_dir, a.rev2_dir, a.fast)
    md, tex, crit = [f"# REV3 depth tables (fingerprint {fp})\n"], [], {"fingerprint": fp}
    for ds in sorted(runs):
        rows = {arm: {s: row_of(R) for s, R in d.items()} for arm, d in runs[ds].items()}
        for arm in ("A0", "C0"):
            if arm in ref.get(ds, {}): rows[arm] = ref[ds][arm]
        wkey = "width_hcp" if all(all(r.get("width_hcp") is not None for r in rows[arm].values()) for arm in rows) else "width_pooled"
        md.append(f"\n## {ds}  (conformal width: {wkey})\n")
        md.append("| arm | seeds | MAE | Dg AUSE | Dg Spearman | width@90 | params | fwd s |\n|---|---|---|---|---|---|---|---|")
        tex.append(f"% {ds}: width = {wkey}")
        for arm in ARMS:
            if arm not in rows: continue
            r = rows[arm]
            vals = lambda k: [x.get(k) for x in r.values()]
            md.append(f"| {arm} | {len(r)} | {ms(vals('mae'))} | {ms(vals('Dg_ause'))} | {ms(vals('Dg_rho'))} | {ms(vals(wkey), '{:.2f}')} | "
                      f"{ms(vals('params'), '{:.0f}') if arm not in ('A0','C0') else '--'} | {ms(vals('fwd_s'), '{:.2f}') if arm not in ('A0','C0') else '--'} |")
            tex.append(f"{LABEL[arm]} & {ms(vals('mae'))} & {ms(vals('Dg_ause'))} & {ms(vals(wkey), '{:.2f}')} \\\\")
        C = crit.setdefault(ds, {})
        # K1 accuracy
        md.append("\n### K1 accuracy (MAE ratios, per seed)\n")
        for num, den in (("A1", "A0"), ("A2", "A0"), ("A1", "C1"), ("C1", "C0"), ("K5", "A0")):
            if num in rows and den in rows:
                seeds, rr = per_seed(rows[num], rows[den], "mae", lambda x, y: x / y)
                C[f"K1 {num}/{den}"] = {"seeds": seeds, "ratios": rr, "mean": float(np.mean(rr)) if rr else None}
                md.append(f"- MAE({num})/MAE({den}) = {np.mean(rr):.4f} (per seed {['%.3f' % x for x in rr]})" if rr else f"- {num}/{den}: no common seeds")
        # K2 decode read-out survives depth
        md.append("\n### K2 decode-layer D_g under depth\n")
        for arm in ("A1", "A2"):
            if arm in rows and "A0" in rows:
                seeds, da = per_seed(rows[arm], rows["A0"], "Dg_ause", lambda x, y: x - y)
                _, wr = per_seed(rows[arm], rows["A0"], wkey, lambda x, y: x / y)
                behind = sum(1 for x in da if x > 0); wider = sum(1 for x in wr if x > 1)
                verdict = bool(seeds) and abs(np.mean(da)) <= 0.02 and abs(np.mean(wr) - 1) <= 0.05 and behind <= 3 and wider <= 3
                C[f"K2 {arm} vs A0"] = {"seeds": seeds, "dAUSE": da, "width_ratio": wr, "behind": behind, "wider": wider, "verdict_no_change": verdict}
                md.append(f"- {arm} vs A0: ΔAUSE {np.mean(da):+.4f} ({arm} behind in {behind}/{len(seeds)}), width ratio {np.mean(wr):.3f} (wider in {wider}/{len(seeds)}) "
                          f"→ {'RESULTS DO NOT CHANGE' if verdict else 'CHANGED'}" if seeds else f"- {arm} vs A0: no common seeds")
        if "A1" in rows and "C1" in rows:
            seeds, da = per_seed(rows["A1"], rows["C1"], "Dg_ause", lambda x, y: x - y)
            _, wr = per_seed(rows["A1"], rows["C1"], wkey, lambda x, y: x / y)
            C["K2 A1 vs C1"] = {"seeds": seeds, "dAUSE": da, "width_ratio": wr,
                                "A1_ahead_ause": sum(1 for x in da if x < 0), "A1_narrower": sum(1 for x in wr if x < 1)}
            md.append(f"- A1 vs C1 (matched): ΔAUSE {np.mean(da):+.4f} (A1 ahead {C['K2 A1 vs C1']['A1_ahead_ause']}/{len(seeds)}), "
                      f"width ratio {np.mean(wr):.3f} (A1 narrower {C['K2 A1 vs C1']['A1_narrower']}/{len(seeds)})" if seeds else "- A1 vs C1: no common seeds")
        # K3 where the read-out lives
        md.append("\n### K3 encoder-layer read-outs (carried to the query) vs the decode D_g, same model\n")
        for arm in ("A1", "A2", "C1"):
            if arm not in runs[ds]: continue
            d = runs[ds][arm]
            names = sorted({n for R in d.values() for n in R["enc_signals"]})
            md.append(f"\n**{arm}** (decode D_g AUSE {ms([R['scores']['Dg']['ause'] for R in d.values()])})\n")
            md.append("| encoder signal | AUSE | Spearman | behind decode D_g (seeds) |\n|---|---|---|---|")
            k3 = {}
            for n in names:
                au = [R["enc_signals"][n]["ause"] for R in d.values() if n in R["enc_signals"]]
                rh = [R["enc_signals"][n]["spearman"] for R in d.values() if n in R["enc_signals"]]
                beh = sum(1 for R in d.values() if n in R["enc_signals"] and R["enc_signals"][n]["ause"] > R["scores"]["Dg"]["ause"])
                k3[n] = {"ause": au, "behind_decode": beh, "n": len(au)}
                md.append(f"| {n} | {ms(au)} | {ms(rh)} | {beh}/{len(au)} |")
            pred_holds = all(v["behind_decode"] >= min(4, v["n"]) for v in k3.values()) if k3 else None
            # extended-scale weights
            w = {}
            for variant in ("self", "noself"):
                ex = [R["extended_scale"][variant] for R in d.values() if R["extended_scale"].get(variant)]
                if ex:
                    terms = ex[0]["terms"]
                    w[variant] = {t: float(np.mean([e["weights_rel"][t] for e in ex])) for t in terms}
                    md.append(f"\nextended scale ({variant}) relative weights: " + ", ".join(f"{t} {v:.3f}" for t, v in w[variant].items()))
            C[f"K3 {arm}"] = {"signals": k3, "P3_holds": pred_holds, "extended_weights": w}
            md.append(f"\nP3 (every encoder read-out behind the decode read-out in ≥4/5 seeds): {pred_holds}")
        # K4 thinning
        md.append("\n### K4 thinning ratio Λ^R/(πΛ) per layer (mean over queries and seeds)\n")
        for arm in ("A1", "A2"):
            if arm not in runs[ds]: continue
            d = runs[ds][arm]
            pis = sorted(next(iter(d.values()))["thinning"].keys(), reverse=True)
            keys = list(next(iter(d.values()))["thinning"][pis[0]].keys())
            md.append(f"\n**{arm}**\n\n| layer/mode | " + " | ".join(f"π={p}" for p in pis) + " |\n|---|" + "---|" * len(pis))
            k4 = {}
            for k in keys:
                vals = [float(np.mean([R["thinning"][p][k]["mean_ratio"] for R in d.values()])) for p in pis]
                k4[k] = dict(zip(pis, vals))
                md.append(f"| {k} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
            C[f"K4 {arm}"] = k4
        if "A0" in ref.get(ds, {}):
            pis = sorted(next(iter(ref[ds]["A0"].values()))["thinning"].keys(), reverse=True)
            md.append("| A0 dec/reenc (REV1) | " + " | ".join(f"{np.mean([r['thinning'][p] for r in ref[ds]['A0'].values()]):.4f}" for p in pis) + " |")
        # K5
        if "K5" in rows and "A0" in rows and "C0" in rows:
            md.append("\n### K5 dense-regime gap (PhysioNet): D_g AUSE K5 vs A0 vs C0\n")
            s5, g5 = per_seed(rows["K5"], rows["C0"], "Dg_ause", lambda x, y: x - y)
            s0, g0 = per_seed(rows["A0"], rows["C0"], "Dg_ause", lambda x, y: x - y)
            C["K5"] = {"gap_K5_minus_C0": g5, "gap_A0_minus_C0": g0, "seeds": s5}
            md.append(f"- gap to C0: A0 {np.mean(g0):+.4f}, K5 {np.mean(g5):+.4f} (narrows: {np.mean(g5) < np.mean(g0)}; closes: {np.mean(g5) <= 0})")
    open(os.path.join(a.dir, "REV3_TABLES.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(a.dir, "REV3_TABLES.tex"), "w").write("\n".join(tex) + "\n")
    with open(os.path.join(a.dir, "REV3_CRITERIA.json"), "w") as _f:
        json.dump(crit, _f, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
    print("\n".join(md))


if __name__ == "__main__":
    main()
