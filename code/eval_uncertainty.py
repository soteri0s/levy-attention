"""Error-ranking evaluation harness: Spearman, AUSE, risk-coverage, AURC.

All metrics are computed per-signal on the SAME query set, against per-query
absolute error |y_hat - y|.  This is the same-backbone protocol argued for in
E2_baselines_and_datasets.md (AUSE is only defined against a model's own oracle,
so cross-architecture AUSE comparison is invalid anyway).
"""
from __future__ import annotations
import numpy as np

if not hasattr(np, "trapezoid"):        # numpy < 2.0 compat (RunPod images vary)
    np.trapezoid = np.trapz


def spearman(u: np.ndarray, e: np.ndarray) -> float:
    ru = np.argsort(np.argsort(u)).astype(np.float64)
    re = np.argsort(np.argsort(e)).astype(np.float64)
    ru -= ru.mean(); re -= re.mean()
    d = np.sqrt((ru ** 2).sum() * (re ** 2).sum())
    return float((ru * re).sum() / d) if d > 0 else 0.0


def sparsification_curve(u: np.ndarray, e: np.ndarray, n_pts: int = 50):
    """Remove queries in DECREASING order of predicted uncertainty u; return the
    mean error of the retained set at each retained fraction."""
    order = np.argsort(-u)                      # most uncertain first
    e_sorted = e[order]
    # retained set at fraction f = the (1-f)-least-uncertain tail
    fracs = np.linspace(0.0, 0.99, n_pts)
    n = len(e)
    curve = []
    csum = np.cumsum(e_sorted[::-1])            # from most certain upward
    for f in fracs:
        keep = n - int(f * n)
        curve.append(csum[keep - 1] / keep)
    return fracs, np.array(curve)


def ause(u: np.ndarray, e: np.ndarray, n_pts: int = 50) -> float:
    """Area between the signal's sparsification curve and the oracle's,
    both normalised by the full-set mean error (Ilg et al. 2018 convention)."""
    f, c_sig = sparsification_curve(u, e, n_pts)
    _, c_or = sparsification_curve(e, e, n_pts)     # oracle ranks by true error
    base = e.mean()
    return float(np.trapezoid((c_sig - c_or) / base, f))


def risk_coverage(u: np.ndarray, e: np.ndarray, n_pts: int = 50):
    """Coverage c -> mean error of the c-fraction of queries ranked MOST reliable."""
    order = np.argsort(u)                        # most certain first
    e_sorted = e[order]
    n = len(e)
    covs = np.linspace(0.05, 1.0, n_pts)
    risks = [e_sorted[:max(1, int(c * n))].mean() for c in covs]
    return covs, np.array(risks)


def aurc(u: np.ndarray, e: np.ndarray, n_pts: int = 50) -> float:
    c, r = risk_coverage(u, e, n_pts)
    return float(np.trapezoid(r, c))


def evaluate_signals(signals: dict[str, np.ndarray], err: np.ndarray) -> dict:
    """signals: name -> per-query uncertainty (higher = less reliable)."""
    out = {}
    for name, u in signals.items():
        u = np.asarray(u, np.float64); e = np.asarray(err, np.float64)
        ok = np.isfinite(u) & np.isfinite(e)
        u, e = u[ok], e[ok]
        if len(u) == 0:
            out[name] = {"spearman": float("nan"), "ause": float("nan"), "aurc": float("nan"), "n": 0}
            continue
        out[name] = {"spearman": spearman(u, e), "ause": ause(u, e),
                     "aurc": aurc(u, e), "n": int(len(u))}
    out["_oracle"] = {"spearman": 1.0, "ause": 0.0,
                      "aurc": aurc(np.asarray(err), np.asarray(err)), "n": int(len(err))}
    return out


def format_table(results: dict, order: list[str] | None = None) -> str:
    names = order or [k for k in results if not k.startswith("_")]
    rows = [f"{'signal':<28}{'Spearman':>10}{'AUSE':>10}{'AURC':>10}"]
    rows.append("-" * 58)
    for k in names:
        r = results[k]
        rows.append(f"{k:<28}{r['spearman']:>10.4f}{r['ause']:>10.4f}{r['aurc']:>10.4f}")
    r = results["_oracle"]
    rows.append(f"{'oracle':<28}{r['spearman']:>10.4f}{r['ause']:>10.4f}{r['aurc']:>10.4f}")
    return "\n".join(rows)
