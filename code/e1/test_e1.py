"""CPU sanity for E1 (no dataset download): fabricate a batch dict in the
benchmark's exact format and drive our Forecaster through THEIR
compute_all_losses, incl. backward, for both variants; check last_sig shapes."""
import sys
import torch

sys.path.append("..")
from lib.evaluation import compute_all_losses
from levy_forecaster import Forecaster

torch.manual_seed(0)
B, L, Lp, D = 4, 30, 12, 7


def fake_batch(device="cpu"):
    om = (torch.rand(B, L, D) < 0.3).float()
    pm = (torch.rand(B, Lp, D) < 0.3).float()
    return {
        "observed_data": torch.rand(B, L, D) * om,
        "observed_tp": torch.sort(torch.rand(B, L) * 0.5, dim=1).values,
        "observed_mask": om,
        "tp_to_predict": torch.sort(0.5 + torch.rand(B, Lp) * 0.5, dim=1).values,
        "data_to_predict": torch.rand(B, Lp, D) * pm,
        "mask_predicted_data": pm,
    }


for variant in ("levy", "softmax"):
    model = Forecaster(D, dim=64, enc_layers=2, heads=4, variant=variant, q_chunk=32)
    bd = fake_batch()
    res = compute_all_losses(model, bd)
    res["loss"].backward()
    assert not torch.isnan(res["loss"]), variant
    pred = model.forecasting(bd["tp_to_predict"], bd["observed_data"],
                             bd["observed_tp"], bd["observed_mask"])
    assert pred.shape == (B, Lp, D)
    if variant == "levy":
        assert set(model.last_sig) >= {"sigma", "trSigmaV", "U", "Lambda"}
        assert all(v.shape == (B, Lp, D) for v in model.last_sig.values())
    print(f"{variant}: loss {res['loss'].item():.4f}  mse {res['mse']:.4f} ok")

# degenerate: empty observation rows must not NaN (fallback path)
bd = fake_batch()
bd["observed_mask"][0] = 0
model = Forecaster(D, dim=64, enc_layers=2, heads=4, variant="levy", q_chunk=32)
res = compute_all_losses(model, bd)
assert not torch.isnan(res["loss"])
print("empty-row fallback ok")
print("\nE1 sanity passed")
