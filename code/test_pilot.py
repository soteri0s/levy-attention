"""Sanity tests for the pilot package (CPU, seconds).

T1  Lambda identity: sum_l lambda_l == tau * sum_i kappa(q,k_i) exactly (grid renorm).
T2  Mean identity:   Monte-Carlo mean of Poisson draws -> a_bar.
T3  sigma_hat is CALIBRATED: empirical deviation ||a - a_bar|| over draws matches
    predicted sigma_hat within tolerance (this is the whole point of section 3.1).
T4  Degenerate case: identical values => trSigmaV ~ 0 => sigma_hat ~ 0,
    while 1/Lambda stays finite -- the case the old signal gets wrong.
T5  Model forward/loss/backward smoke test + signal shapes.
"""
import math
import torch

from levy_layer import LevyTimeAttention
from model import PilotModel
from data_physionet import VARS

torch.manual_seed(0)


def make_inputs(B=2, m=6, n=40, dim=32):
    q_feat = torch.randn(B, m, dim)
    k_feat = torch.randn(B, n, dim)
    q_time = torch.rand(B, m)
    k_time = torch.rand(B, n)
    mask = torch.ones(B, n, dtype=torch.bool)
    return q_feat, q_time, k_feat, k_time, mask


def test_lambda_identity():
    layer = LevyTimeAttention(32, num_heads=2, tau=0.5).eval()
    q_feat, q_time, k_feat, k_time, mask = make_inputs()
    with torch.no_grad():
        _, sig = layer(q_feat, q_time, k_feat, k_time, key_mask=mask)
        # recompute tau * sum_i kappa directly
        q = layer._fold(layer.q_proj(q_feat)); k = layer._fold(layer.k_proj(k_feat))
        qn = torch.nn.functional.normalize(q, dim=-1)
        kn = torch.nn.functional.normalize(k, dim=-1)
        kap = torch.exp(layer.xi * torch.bmm(qn, kn.transpose(1, 2)))
        Lam_direct = (layer.tau * kap.sum(-1)).reshape(2, layer.h, -1).mean(1)
    rel = ((sig["Lambda"] - Lam_direct).abs() / Lam_direct).max()
    assert rel < 1e-4, f"Lambda identity violated: rel err {rel:.2e}"
    print(f"T1 ok  (max rel err {rel:.2e})")


def test_mean_and_sigma_calibration(n_draw=4000):
    """Single-head so per-head quantities are directly comparable."""
    layer = LevyTimeAttention(16, num_heads=1, tau=0.5).eval()
    q_feat, q_time, k_feat, k_time, mask = make_inputs(B=1, m=4, n=30, dim=16)
    with torch.no_grad():
        layer.mode = "mean"
        a_bar, sig = layer(q_feat, q_time, k_feat, k_time, key_mask=mask)
        A, _ = layer.k_draw_spread(q_feat, q_time, k_feat, k_time,
                                   key_mask=mask, K=n_draw)      # (K,BH,m,dh)
        # T2: mean identity (pre-projection space)
        q = layer._fold(layer.q_proj(q_feat)); k = layer._fold(layer.k_proj(k_feat))
        v = layer._fold(layer.v_proj(k_feat))
        qn = torch.nn.functional.normalize(q, dim=-1)
        kn = torch.nn.functional.normalize(k, dim=-1)
        kap = torch.exp(layer.xi * torch.bmm(qn, kn.transpose(1, 2)))
        moll = layer._mollifier_from(layer._key_bin_gauss(k_feat, k_time, mask))
        lam = layer.tau * layer.delta * torch.bmm(kap, moll)
        V = layer._field_from(layer._key_bin_gauss(k_feat, k_time, mask), v)
        a_mean_ref = torch.bmm(lam, V) / (lam.sum(-1, keepdim=True) + 1e-12)
        mc_mean_err = (A.mean(0) - a_mean_ref).norm(dim=-1).max()
        assert mc_mean_err < 0.05, f"mean identity: {mc_mean_err:.3f}"
        # T3: calibration of sigma_hat against empirical deviation
        emp_dev = (A - a_mean_ref.unsqueeze(0)).norm(dim=-1).pow(2).mean(0).sqrt()  # (BH,m)
        pred = sig["sigma"].reshape(-1)                                              # (m,)
        ratio = (emp_dev.reshape(-1) / (pred + 1e-9))
        assert (ratio.log().abs() < math.log(1.35)).all(), \
            f"sigma_hat miscalibrated: ratios {ratio.tolist()}"
    print(f"T2 ok  (MC mean err {mc_mean_err:.4f})")
    print(f"T3 ok  (emp/pred sigma ratios {['%.2f' % r for r in ratio.tolist()]})")


def test_degenerate_identical_values():
    layer = LevyTimeAttention(16, num_heads=1, tau=0.5).eval()
    q_feat, q_time, k_feat, k_time, mask = make_inputs(B=1, m=4, n=30, dim=16)
    k_same = k_feat[:, :1, :].expand_as(k_feat).contiguous()   # identical keys=values
    with torch.no_grad():
        _, sig = layer(q_feat, q_time, k_same, k_time, key_mask=mask)
    assert sig["sigma"].max() < 1e-3, f"sigma should vanish, got {sig['sigma'].max():.4f}"
    assert sig["U"].min() > 0, "1/Lambda finite (and hence WRONG here) as expected"
    print(f"T4 ok  (sigma {sig['sigma'].max():.2e} ~ 0 while 1/Lambda {sig['U'].mean():.2e} > 0)")


def test_model_smoke():
    B, n, m = 3, 50, 10
    batch = {
        "obs_time": torch.rand(B, n), "obs_var": torch.randint(0, len(VARS), (B, n)),
        "obs_val": torch.randn(B, n), "obs_mask": torch.ones(B, n, dtype=torch.bool),
        "q_time": torch.rand(B, m), "q_var": torch.randint(0, len(VARS), (B, m)),
        "q_val": torch.randn(B, m), "q_mask": torch.ones(B, m, dtype=torch.bool),
    }
    for variant in ("levy", "softmax"):
        model = PilotModel(len(VARS), dim=64, enc_layers=2, heads=4, variant=variant)
        loss = model.loss(batch)
        loss.backward()
        mu, _, sig = model(batch)
        assert mu.shape == (B, m)
        assert all(v.shape == (B, m) for v in sig.values())
        assert not torch.isnan(loss)
    print("T5 ok  (both variants forward/backward, signal shapes fine)")


if __name__ == "__main__":
    test_lambda_identity()
    test_mean_and_sigma_calibration()
    test_degenerate_identical_values()
    test_model_smoke()
    print("\nall tests passed")
