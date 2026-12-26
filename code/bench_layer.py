"""Microbenchmark: Levy vs softmax decode layer, forward+backward wall-clock.

Backs (or corrects) the constant-factor overhead claim. Fixed realistic shapes
(the pilot operating point), 200 timed iterations after 20 warmup, GPU-synced.
Output: results_bench_layer.json
"""
from __future__ import annotations
import json, time
import torch

from levy_layer import LevyTimeAttention, SoftmaxTimeAttention

B, N, M, DIM, HEADS = 32, 512, 128, 128, 4


def bench(layer, device, iters=200, warm=20):
    q = torch.randn(B, M, DIM, device=device, requires_grad=True)
    k = torch.randn(B, N, DIM, device=device)
    qt = torch.rand(B, M, device=device)
    kt = torch.rand(B, N, device=device)
    km = torch.ones(B, N, dtype=torch.bool, device=device)
    def step():
        out, _ = layer(q, qt, k, kt, key_mask=km)
        out.sum().backward()
        q.grad = None
    for _ in range(warm):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000.0          # ms/iter


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    levy = LevyTimeAttention(DIM, num_heads=HEADS, eps=1/16, tau=0.5,
                             chan_axis=True, eps_v=1/8).to(device)
    soft = SoftmaxTimeAttention(DIM, num_heads=HEADS).to(device)
    ms_l = bench(levy, device)
    ms_s = bench(soft, device)
    out = {"device": device, "shapes": dict(B=B, n=N, m=M, dim=DIM, heads=HEADS,
                                            L=levy.L),
           "levy_ms": ms_l, "softmax_ms": ms_s, "ratio": ms_l / ms_s}
    print(json.dumps(out, indent=2))
    with open("results_bench_layer.json", "w") as f:
        json.dump(out, f, indent=2)
    print("BENCH_DONE")


if __name__ == "__main__":
    main()
