#!/bin/bash
# E1: full sequence on a fresh pod. Run from t-PatchGNN/e1/.
# Stage 0 reproduces THEIR t-PatchGNN number on physionet (the anchor check),
# stages 1-3 run our levy + softmax control on the three open datasets, 3 seeds.
set +e   # tolerant: one failed run must not kill the sequence
LOG=run_e1.log
echo "=== E1 start $(date) ===" | tee -a $LOG

# --- Stage 0: anchor check (their model, their code, 1 seed) --------------
if [ ! -f anchor_done ]; then
  echo "--- Stage 0: t-PatchGNN anchor on physionet (expect MSE ~4.98e-3)" | tee -a $LOG
  (cd ../tPatchGNN && python run_models.py \
      --dataset physionet --state def --history 24 \
      --patience 10 --batch_size 32 --lr 1e-3 \
      --patch_size 8 --stride 8 --nhead 1 --tf_layer 1 --nlayer 1 \
      --te_dim 10 --node_dim 10 --hid_dim 64 \
      --outlayer Linear --seed 1 --gpu 0 || echo "ANCHOR FAILED (non-fatal)") 2>&1 | tail -6 | tee -a $LOG
  touch anchor_done
fi

# --- Stages 1-3: ours ------------------------------------------------------
for seed in 1 2 3; do
  for model in levy softmax; do
    echo "--- physionet $model seed $seed" | tee -a $LOG
    python -u train_e1.py --dataset physionet --history 24 --batch_size 32 \
        --model $model --seed $seed 2>&1 | tail -12 | tee -a $LOG

    echo "--- activity $model seed $seed" | tee -a $LOG
    python -u train_e1.py --dataset activity --history 3000 --batch_size 32 \
        --model $model --seed $seed 2>&1 | tail -12 | tee -a $LOG

    echo "--- ushcn $model seed $seed" | tee -a $LOG
    python -u train_e1.py --dataset ushcn --history 24 --batch_size 192 \
        --model $model --seed $seed 2>&1 | tail -12 | tee -a $LOG
  done
done
echo "=== E1 done $(date) ===" | tee -a $LOG
