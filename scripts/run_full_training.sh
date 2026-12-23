#!/bin/bash
# Retrain on all 251 speakers (data/processed_full): PCA refit, then 4 AE runs in parallel.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
D=data/processed_full
( ulimit -v 20000000; $PY scripts/train_pca.py --data $D > logs/train_pca_full.out 2>&1 ) || { echo PCA_FAILED; exit 1; }
rm -f results/train_log_ae_*.csv
for k in 4 8 16; do
  $PY scripts/train_ae.py --data $D --kbps $k --max-steps 6000 --max-minutes 150 --val-size 64 --threads 1 --workers 1 > logs/train_ae_${k}k.out 2>&1 &
done
$PY scripts/train_ae.py --data $D --kbps 8 --clean-frac 1.0 --max-steps 6000 --max-minutes 150 --val-size 64 --threads 1 --workers 1 --out checkpoints/ae_8k_nochan.pt > logs/train_ae_8k_nochan.out 2>&1 &
wait
echo ALL_TRAINING_DONE > logs/full_training.done
