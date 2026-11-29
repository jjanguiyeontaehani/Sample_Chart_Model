#!/bin/bash
# usage: scripts/run_exps.sh NAME "--set a=b ..." [extra train args]; logs to runs/exp_NAME.log, metrics to runs/metrics.jsonl
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
F=_1h_alpaca_2016-01-01_2026-11-29.csv; D=data/alpaca
name=$1; shift
PYTHONUNBUFFERED=1 PYTHONUTF8=1 $PY model/train.py --data $D/AAPL$F $D/GOOGL$F $D/QQQ$F $D/TQQQ$F --config configs/default.toml \
  --device cuda --checkpoint-path checkpoints/exp_$name.pt "$@" > runs/exp_$name.log 2>&1
