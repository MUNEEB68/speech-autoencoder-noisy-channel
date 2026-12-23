#!/bin/bash
# Waits for run_full_training.sh, then evaluates, plots and writes demo audio.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while [ ! -f logs/full_training.done ]; do sleep 30; done
$PY scripts/evaluate.py --data data/processed_full --ae checkpoints/ae_4k.pt,checkpoints/ae_8k.pt,checkpoints/ae_16k.pt,checkpoints/ae_8k_nochan.pt --workers 8 > logs/evaluate.out 2>&1
$PY scripts/make_plots.py > logs/plots.out 2>&1
$PY scripts/demo_audio.py > logs/demo.out 2>&1
echo ALL_EVAL_DONE > logs/full_eval.done
