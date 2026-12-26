#!/bin/bash
cd /workspace/rev1_run
echo "START $(date -u)"; nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tail -1
tar -xzf rev1c_package.tar.gz
cd rev1c
pip install -q scipy scikit-learn 2>&1 | tail -1
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then echo "CUDA_FAIL"; touch ../CUDA_FAIL; exit 1; fi
python -c "import torch; x=torch.randn(64,64,device='cuda'); print('cuda ok', float((x@x).sum()))" || { echo "CUDA_FAIL"; touch ../CUDA_FAIL; exit 1; }
echo "=== SELFTEST"; python run_rev1c.py --selftest 2>&1 | tail -2
echo "=== SMOKE"; python run_rev1c.py --fast --rho 0.5 2>&1 | grep -v ' epoch ' | tail -2
for r in 0.7 0.5 0.3; do
  for s in 0 1 2 3 4; do
    echo "=== USHCN rho $r seed $s $(date -u)"; python run_rev1c.py --dataset ushcn --rho $r --seed $s > log_c_ushcn_r${r}_s$s.txt 2>&1; grep -v ' epoch ' log_c_ushcn_r${r}_s$s.txt | tail -3
  done
done
for r in 0.7 0.5 0.3; do
  for s in 0 1 2 3 4; do
    echo "=== PHYSIONET rho $r seed $s $(date -u)"; python run_rev1c.py --dataset physionet --rho $r --seed $s > log_c_physionet_r${r}_s$s.txt 2>&1; grep -v ' epoch ' log_c_physionet_r${r}_s$s.txt | tail -3
  done
done
echo "=== SCORE"; python score_rev1c.py --rev1-dir rev1_json --rev1b-dir rev1b_json > scorec.log 2>&1; tail -5 scorec.log
tar -czf ../rev1c_out.tgz rev1c_*_seed*.json log_c_*.txt scorec.log REV1C_* 2>/dev/null; ls -la ../rev1c_out.tgz
tar -czf ../rev1c_npz.tgz rev1c_*_seed*_arrays.npz 2>/dev/null; ls -la ../rev1c_npz.tgz
echo "END $(date -u)"
