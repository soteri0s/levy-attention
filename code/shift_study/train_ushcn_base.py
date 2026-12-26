"""DEVIATION-1 of PROTOCOL_CONF2: reproduce the companion's USHCN base checkpoints.

The companion paper reports these models; their .pt files were never saved. This
script re-runs the registered recipe verbatim -- the same seeding, the same
make_data_ushcn split, the same 60/64/3e-4 schedule as run_ushcn_suite.py -- and
saves ushcn_base_seed{k}.pt.

Faithfulness check: the reproduced test MAE is compared against the companion's
recorded base_test_mae for the same seed. A reproduction that lands outside a
generous tolerance is reported loudly, because a silently different checkpoint
would invalidate stream C3.

    python train_ushcn_base.py --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from data_ushcn_interp import make_data_ushcn, N_VARS_USHCN
from model import PilotModel
from train_pilot import train, collect

CFG = dict(dim=128, enc_layers=3, heads=4, variant="levy",
           eps=0.0625, tau=0.5, chan_axis=True, eps_v=0.125)
EPOCHS, BS, LR = 60, 64, 3e-4                     # companion recipe, not re-chosen

# results_final/w3/results_ushcn_suite_seed{k}.json, base_test_mae
COMPANION_MAE = {0: 0.33101, 1: 0.29547, 2: 0.30231, 3: 0.30415, 4: 0.27734}
TOL = 0.15                                        # 15% relative, generous


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for seed in args.seeds:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)          # as run_ushcn_suite.py
        tr, va, te, te_dl = make_data_ushcn(seed, BS)
        m = PilotModel(N_VARS_USHCN, **CFG).to(device)
        train(m, tr, va, args.epochs, BS, LR, device, f"u{seed}")
        torch.save(m.state_dict(), f"ushcn_base_seed{seed}.pt")
        err, _ = collect(m, te_dl, device)
        mae = float(err.mean())
        ref = COMPANION_MAE[seed]
        rel = abs(mae - ref) / ref
        ok = rel <= TOL
        out[seed] = {"mae": mae, "companion_mae": ref, "rel_gap": rel, "ok": ok,
                     "minutes": (time.time() - t0) / 60}
        print(f"[ushcn seed {seed}] test MAE {mae:.5f} vs companion {ref:.5f} "
              f"({rel*100:.1f}% gap) {'OK' if ok else '<<<< OUT OF TOLERANCE'} "
              f"({out[seed]['minutes']:.1f} min)", flush=True)
        json.dump(out, open("ushcn_repro.json", "w"), indent=2)
    bad = [s for s, v in out.items() if not v["ok"]]
    if bad:
        print(f"WARNING: seeds {bad} reproduced outside {TOL*100:.0f}% of the "
              f"companion MAE. Stream C3 rests on these checkpoints -- report this "
              f"alongside any C3 result.", flush=True)
    print("USHCN_REPRO_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
