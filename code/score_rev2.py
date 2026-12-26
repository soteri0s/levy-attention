"""DECLARED_REV2 rescoring (second TMLR review). Zero-cost: reads the stored REV1/REV1b/REV1c
per-query arrays; trains nothing, runs no forward pass.

  python3 score_rev2.py --selftest          # R2-5 (must pass before anything else)
  python3 score_rev2.py --run               # R2-0 .. R2-3 on every stored run
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import libload
L, EU = libload.L, libload.EU

ALPHAS = L.ALPHAS
N_SUB = 200
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(_REPO, "results")
OUT = os.path.join(_REPO, "results", "rev2")


# ---------------------------------------------------------------------------
# calibration procedures
# ---------------------------------------------------------------------------
def pooled_q(R, rid, alpha):
    return L.conformal_q(R, alpha)


def hcp_q(R, rid, alpha):
    """Hierarchical split conformal (Lee, Barber & Willett 2023): each of the K calibration
    records carries total mass 1/(K+1), split equally over its targets, plus 1/(K+1) at +inf."""
    _, inv, cnt = np.unique(rid, return_inverse=True, return_counts=True)
    K = len(cnt)
    w = 1.0 / ((K + 1) * cnt[inv])
    o = np.argsort(R, kind="stable")
    cw = np.cumsum(w[o])
    j = np.searchsorted(cw, 1 - alpha - 1e-12)
    return float(R[o][j]) if j < len(R) else float("inf")


def groups(rid):
    _, inv, cnt = np.unique(rid, return_inverse=True, return_counts=True)
    o = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return o, starts, cnt


def subsample_q(R, rid, alpha, rng, grp=None):
    """One uniformly drawn target per record, then standard split conformal (n = K)."""
    o, starts, cnt = grp if grp is not None else groups(rid)
    pick = o[starts + (rng.random(len(cnt)) * cnt).astype(int)]
    return L.conformal_q(R[pick], alpha)


class RecIndex:
    def __init__(self, rid):
        _, self.inv, self.cnt = np.unique(rid, return_inverse=True, return_counts=True)

    def avg(self, covered):
        return float((np.bincount(self.inv, weights=covered.astype(float), minlength=len(self.cnt)) / self.cnt).mean())


def record_avg(covered, rid):
    return RecIndex(rid).avg(covered)


def metrics(mu_t, s_t, y_t, ri_t, mult, alpha):
    if not np.isfinite(mult):
        return {"coverage": 1.0, "coverage_record": 1.0, "median_width": float("inf"),
                "mean_width": float("inf"), "interval_score": float("inf")}
    m = L.interval_metrics(mu_t, s_t, y_t, mult, alpha)
    lo, hi = mu_t - mult * s_t, mu_t + mult * s_t
    m["coverage_record"] = ri_t.avg((y_t >= lo) & (y_t <= hi))
    return m


def calib_blocks(R_q, rid_q, mu_t, s_t, y_t, rid_t, seed):
    """All three procedures for one (score set, test scale)."""
    out = {}
    rng = np.random.default_rng(seed)
    ri_t = RecIndex(rid_t)
    grp = groups(rid_q)
    for alpha in ALPHAS:
        k = f"conf@{int(round((1 - alpha) * 100))}"
        out[f"pooled/{k}"] = metrics(mu_t, s_t, y_t, ri_t, pooled_q(R_q, rid_q, alpha), alpha)
        out[f"hcp/{k}"] = metrics(mu_t, s_t, y_t, ri_t, hcp_q(R_q, rid_q, alpha), alpha)
        subs = [metrics(mu_t, s_t, y_t, ri_t, subsample_q(R_q, rid_q, alpha, rng, grp), alpha) for _ in range(N_SUB)]
        out[f"sub/{k}"] = {f: float(np.mean([s[f] for s in subs])) for f in subs[0]}
        out[f"sub/{k}"].update({f + "_sd": float(np.std([s[f] for s in subs])) for f in ("coverage", "coverage_record", "median_width")})
    return out


# ---------------------------------------------------------------------------
# R2-5 selftest
# ---------------------------------------------------------------------------
def synth(K, scenario, rng, rho=0.7):
    sig = np.exp(rng.normal(0, 0.6, K))
    if scenario == "S1":
        N = rng.integers(30, 131, K)
    else:  # S2: large records are easy
        r = np.argsort(np.argsort(sig)) / max(K - 1, 1)
        N = np.round(130 - 100 * r).astype(int)
    eta = rng.normal(0, 1, K)
    rid = np.repeat(np.arange(K), N)
    e = sig[rid] * (np.sqrt(rho) * eta[rid] + np.sqrt(1 - rho) * rng.normal(0, 1, N.sum()))
    return np.abs(e), rid


def selftest(reps=2000):
    rng = np.random.default_rng(20261008)
    res, ok = [], True
    for scen in ("S1", "S2"):
        for K in (80, 300):
            for alpha in (0.1, 0.05):
                cov = {"hcp": [], "pooled": [], "sub": []}
                for _ in range(reps):
                    Rc, rc = synth(K, scen, rng)
                    Rt, rt = synth(200, scen, rng)
                    for name, q in (("hcp", hcp_q(Rc, rc, alpha)), ("pooled", pooled_q(Rc, rc, alpha)),
                                    ("sub", subsample_q(Rc, rc, alpha, rng))):
                        cov[name].append(record_avg(Rt <= q, rt))
                row = {"scenario": scen, "K": K, "alpha": alpha}
                for name, v in cov.items():
                    v = np.array(v); row[name] = float(v.mean()); row[name + "_se"] = float(v.std() / np.sqrt(reps))
                lo = 1 - alpha - 3 * row["hcp_se"]; hi = 1 - alpha + 2 / (K + 1) + 3 * row["hcp_se"]
                row["hcp_pass"] = bool(lo <= row["hcp"] <= hi)
                ok &= row["hcp_pass"]
                res.append(row)
                print(f"{scen} K={K:3d} a={alpha:.2f} | HCP {row['hcp']:.4f}±{row['hcp_se']:.4f} "
                      f"[{lo:.4f},{hi:.4f}] {'PASS' if row['hcp_pass'] else 'FAIL'} | pooled {row['pooled']:.4f} "
                      f"| subsample {row['sub']:.4f}", flush=True)
    # unit check: HCP equals standard split conformal when every record has one target
    Rc = rng.random(500); rc = np.arange(500)
    for a in ALPHAS:
        assert hcp_q(Rc, rc, a) == L.conformal_q(Rc, a), "HCP != split conformal at N_k=1"
    print("unit: HCP == split conformal at N_k = 1  PASS")
    os.makedirs(OUT, exist_ok=True)
    json.dump({"selftest": res, "pass": bool(ok)}, open(f"{OUT}/SELFTEST_T5prime.json", "w"), indent=1)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_npz(paths):
    d = {}
    for p in paths:
        z = np.load(p, allow_pickle=True)
        d.update({k: z[k] for k in z.files})
    return d


def sub(arr, pref):
    p = pref + "/"
    return {k[len(p):]: v for k, v in arr.items() if k.startswith(p)}


REV1_PREF = {"levy": "levy", "softmax": "soft", "dotsoftmax": "dot", "ensemble": "ens",
             "nll": "nll", "betanll": "betanll", "tnp": "tnp"}


def runs():
    """Yield (tag, family, ds, seed, rho, streams) with streams[name] = (card dict, val, test, rid_val, rid_test, A)."""
    out = []
    for f in sorted(glob.glob(f"{ROOT}/rev1/rev1_*_seed[0-9].json")):
        out.append(("rev1", f))
    for f in sorted(glob.glob(f"{ROOT}/rev1b/rev1b_*_seed[0-9].json")):
        out.append(("rev1b", f))
    for f in sorted(glob.glob(f"{ROOT}/rev1c/rev1c_*_seed[0-9].json")):
        out.append(("rev1c", f))
    return out


def build(family, jpath):
    R = json.load(open(jpath))
    ds, seed = R["dataset"], R["seed"]
    base = os.path.basename(jpath)[:-5]
    d = os.path.dirname(jpath)
    arr = load_npz(sorted(glob.glob(f"{d}/arrays/{base}_arrays*.npz")))
    streams = {}
    if family == "rev1":
        lv, lt = sub(arr, "levy_val"), sub(arr, "levy_test")
        A = arr["split_A"].astype(bool)
        A2, _ = L.record_split(lv["rid"], seed)
        assert (A == A2).all(), "stored split_A differs from record_split"
        for name, card in R["scores"].items():
            v, t = sub(arr, REV1_PREF[name] + "_val"), sub(arr, REV1_PREF[name] + "_test")
            assert np.array_equal(v["y"], lv["y"]) and np.array_equal(t["y"], lt["y"]), name
            streams[name] = (card, v, t, lv["rid"], lt["rid"], A, lv)
    elif family == "rev1b":
        for kind, blk in R["results"].items():
            v, t = sub(arr, kind + "_val"), sub(arr, kind + "_test")
            A, _ = L.record_split(v["rid"], seed)
            streams["b_" + kind] = (blk["scores"], v, t, v["rid"], t["rid"], A, None)
    else:
        lv, lt = sub(arr, "levy_val"), sub(arr, "levy_test")
        A, _ = L.record_split(lv["rid"], seed)
        for name, card in R["scores"].items():
            pref = {"levy": "levy", "softmax": "softmax"}[name]
            v, t = sub(arr, pref + "_val"), sub(arr, pref + "_test")
            assert np.array_equal(t["y"], lt["y"]), name
            streams[name] = (card, v, t, lv["rid"], lt["rid"], A, lv)
    return R, streams


# ---------------------------------------------------------------------------
# scoring one run
# ---------------------------------------------------------------------------
def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def score_signal(name, card, v, t, rid_v, rid_t, A, seed, mism):
    B = ~A
    mu_v, y_v, mu_t, y_t = v["mu"], v["y"], t["mu"], t["y"]
    e_t = y_t - mu_t
    out = {"positive_scale": card.get("positive_scale")}
    if name.startswith("decomp["):
        dname = name[len("decomp["):].split(",")[0]
        U_v, U_t = v["U"], t["U"]
        _, _, s_full = L.fit_decomp_crps(v[dname], U_v, mu_v, y_v, t[dname], U_t)
        out["ause_sq"] = float(EU.ause(s_full, e_t ** 2))
        out["ause_abs_check"] = float(EU.ause(s_full, np.abs(e_t)))
        for tag, (F_, Q_) in {"AB": (A, B), "BA": (B, A)}.items():
            fitF, _, s_tF = L.fit_decomp_crps(v[dname][F_], U_v[F_], mu_v[F_], y_v[F_], t[dname], U_t)
            s_q = L.decomp_apply(fitF, v[dname][Q_], U_v[Q_])
            R_q = np.abs(y_v[Q_] - mu_v[Q_]) / s_q
            blk = calib_blocks(R_q, rid_v[Q_], mu_t, s_tF, y_t, rid_t, seed)
            for k in ("conf@80", "conf@90", "conf@95"):
                old = card[f"conformal_{tag}"][k]
                if not (close(blk[f"pooled/{k}"]["coverage"], old["coverage"]) and close(blk[f"pooled/{k}"]["median_width"], old["median_width"])):
                    mism.append((name, tag, k, blk[f"pooled/{k}"]["coverage"], old["coverage"]))
            out[tag] = blk
        return out
    u_v, u_t = v[name], t[name]
    out["ause_sq"] = float(EU.ause(u_t, e_t ** 2))
    out["ause_abs_check"] = float(EU.ause(u_t, np.abs(e_t)))
    if not close(out["ause_abs_check"], card["ause"], 1e-7):
        mism.append((name, "ause", "", out["ause_abs_check"], card["ause"]))
    for tag, (F_, Q_) in {"AB": (A, B), "BA": (B, A)}.items():
        uf_s, _ = L.robust_standardise(u_v[F_], u_v[F_])
        _, uq_s = L.robust_standardise(u_v[F_], u_v[Q_])
        _, ut_s = L.robust_standardise(u_v[F_], u_t)
        fit = L.fit_affine_crps(uf_s, mu_v[F_], y_v[F_])
        s_q, s_t = L.apply_affine(fit, uq_s), L.apply_affine(fit, ut_s)
        R_q = np.abs(y_v[Q_] - mu_v[Q_]) / s_q
        blk = calib_blocks(R_q, rid_v[Q_], mu_t, s_t, y_t, rid_t, seed)
        if card.get("positive_scale"):
            uq_p, ut_p = np.maximum(u_v[Q_], 1e-9), np.maximum(u_t, 1e-9)
            pf = calib_blocks(np.abs(y_v[Q_] - mu_v[Q_]) / uq_p, rid_v[Q_], mu_t, ut_p, y_t, rid_t, seed + 1)
            blk.update({k.replace("/", "_pf/"): val for k, val in pf.items()})
        for k in ("conf@80", "conf@90", "conf@95"):
            old = card[f"conformal_{tag}"][k]
            new = blk[f"pooled/{k}"]
            if not (close(new["coverage"], old["coverage"]) and close(new["median_width"], old["median_width"])):
                mism.append((name, tag, k, new["coverage"], old["coverage"]))
            if card.get("positive_scale") and (k + "_paramfree") in card[f"conformal_{tag}"]:
                oldp = card[f"conformal_{tag}"][k + "_paramfree"]; newp = blk[f"pooled_pf/{k}"]
                if not (close(newp["coverage"], oldp["coverage"]) and close(newp["median_width"], oldp["median_width"])):
                    mism.append((name, tag, k + "_pf", newp["coverage"], oldp["coverage"]))
        out[tag] = blk
    return out


def locscale(Dg, e, n_bins=10):
    q = np.quantile(Dg, np.linspace(0, 1, n_bins + 1))
    rows = []
    for i in range(n_bins):
        m = (Dg >= q[i]) & ((Dg <= q[i + 1]) if i == n_bins - 1 else (Dg < q[i + 1]))
        z = e[m] / np.sqrt(np.mean(e[m] ** 2))
        rows.append({"bin": i, "n": int(m.sum()), "mean_Dg": float(Dg[m].mean()), "rms": float(np.sqrt(np.mean(e[m] ** 2))),
                     "kappa": float(np.mean(np.abs(z))), "q90": float(np.quantile(np.abs(z), 0.9))})
    k = [r["kappa"] for r in rows[1:]]; q9 = [r["q90"] for r in rows[1:]]
    return {"bins": rows, "kappa_max_over_min_2to10": float(max(k) / min(k)), "q90_max_over_min_2to10": float(max(q9) / min(q9))}


def score_run(item):
    family, jpath = item
    t0 = time.time()
    base0 = os.path.basename(jpath)[:-5]
    if os.path.exists(f"{OUT}/{base0}_rev2.json"):
        print(f"{base0}: exists, skipped", flush=True)
        return base0, len(json.load(open(f"{OUT}/{base0}_rev2.json"))["mismatches"])
    R, streams = build(family, jpath)
    mism, res = [], {}
    for sname, (cards, v, t, rid_v, rid_t, A, lv) in streams.items():
        res[sname] = {}
        for sig, card in cards.items():
            if "conformal_AB" not in card and not sig.startswith("decomp["):
                continue
            res[sname][sig] = score_signal(sig, card, v, t, rid_v, rid_t, A, R["seed"], mism)
    diag = {}
    if family in ("rev1", "rev1c"):
        lt = streams["levy"][2]
        diag["levy_Dg"] = locscale(lt["Dg"], lt["y"] - lt["mu"])
    if family == "rev1b":
        for k in ("b_softmax", "b_dotsoftmax"):
            t = streams[k][2]; diag[k + "_Dg"] = locscale(t["Dg"], t["y"] - t["mu"])
    out = {"family": family, "file": jpath, "dataset": R["dataset"], "seed": R["seed"], "rho": R.get("constants", {}).get("rho", None),
           "K_val_records": {s: int(len(np.unique(streams[s][3]))) for s in streams},
           "K_test_records": {s: int(len(np.unique(streams[s][4]))) for s in streams},
           "mismatches": mism, "scores": res, "locscale": diag, "seconds": round(time.time() - t0, 1)}
    base = os.path.basename(jpath)[:-5]
    json.dump(out, open(f"{OUT}/{base}_rev2.json", "w"), indent=1)
    print(f"{base}: {len(mism)} mismatches, {out['seconds']} s", flush=True)
    return base, len(mism)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.run:
        st = json.load(open(f"{OUT}/SELFTEST_T5prime.json"))
        assert st["pass"], "selftest has not passed"
        items = [it for it in runs() if a.only is None or a.only in it[1]]
        with Pool(a.procs) as p:
            r = p.map(score_run, items, chunksize=1)
        bad = [x for x in r if x[1]]
        print("RUN DONE;", "all rows reproduce" if not bad else f"MISMATCHES in {bad}")
