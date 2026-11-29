#!/bin/bash
# Final vol/regime/direction runs (3 walk-forward folds; TF 3 seeds). HP chosen on fold0/1 val (runs/vol/tuning_val_f01.jsonl).
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
export PYTHONUTF8=1 PYTHONWARNINGS=ignore
cd "$(dirname "$0")/.."
VOL="--lr 1e-4 --dim 64 --drop 0.1"; DIR="--lr 1e-4 --dim 32 --drop 0.2"
if [ "$1" = cpu ]; then
  $PY scripts/vol_exp.py --task vol --feats base --models baselines hgb > runs/vol/log_vol_base_cpu.txt 2>&1
  $PY scripts/vol_exp.py --task vol --feats exog --models harx hgb > runs/vol/log_vol_exog_cpu.txt 2>&1
  $PY scripts/vol_exp.py --task dir --feats base --models hgb > runs/vol/log_dir_base_cpu.txt 2>&1
  $PY scripts/vol_exp.py --task dir --feats exog --models hgb > runs/vol/log_dir_exog_cpu.txt 2>&1
else
  for f in base exog; do
    $PY scripts/vol_exp.py --task vol --feats $f --models tf --seeds 0 1 2 $VOL > runs/vol/log_vol_${f}_tf.txt 2>&1
    $PY scripts/vol_exp.py --task dir --feats $f --models tf --seeds 0 1 2 $DIR > runs/vol/log_dir_${f}_tf.txt 2>&1
  done
fi
