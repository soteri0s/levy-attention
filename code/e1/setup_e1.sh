#!/bin/bash
# Fresh-pod bootstrap for E1. Expects e1.tar.gz uploaded at /workspace.
set -e
cd /workspace
if [ ! -d t-PatchGNN ]; then
  git clone --depth 1 https://github.com/usail-hkust/t-PatchGNN.git
fi
cd t-PatchGNN/data/physionet && unzip -n -q processed.zip 2>/dev/null || true
cd /workspace/t-PatchGNN
tar xzf /workspace/e1.tar.gz          # -> e1/
pip install -q scikit-learn pandas tqdm
cd e1 && python test_e1.py
echo "setup complete -- launch with: cd /workspace/t-PatchGNN/e1 && nohup bash run_e1.sh > e1.log 2>&1 &"
