# 4-symbol signal Transformer (final_w32_wf setting, runs/experiments_sample.md): per-batch vs grad_accum="epoch".
# 3 walk-forward folds; selection on val objective only; test reported once per run.
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
F=_1h_alpaca_2016-01-01_2026-11-29.csv; D=data/alpaca
S="--set window_size=32 --set dim_model=64 --set dim_ff=128 --set num_layers=1 --set dropout=0.3 --set batch_size=64
   --set learning_rate=1e-4 --set weight_decay=0.1 --set loss_weights=[0.0,1.0,0.0] --set signal_threshold_mode=val_f1
   --set seed=218 --set walk_forward_folds=3"
run() { name=$1; shift; PYTHONUNBUFFERED=1 PYTHONUTF8=1 $PY model/train.py --data $D/AAPL$F $D/GOOGL$F $D/QQQ$F $D/TQQQ$F \
  --config configs/default.toml --device cuda --checkpoint-path checkpoints/accum_$name.pt $S "$@" \
  --set metrics_log_path=runs/accum/sig_metrics.jsonl > runs/accum/sig_$name.log 2>&1; }
run pb   --set epoch=60 --set early_stopping_patience=8 --set num_seeds=3
for lr in 3e-3 1e-3; do
  run ep_lr$lr --set grad_accum=epoch --set epoch=300 --set early_stopping_patience=30 --set learning_rate=$lr --set num_seeds=1
done
