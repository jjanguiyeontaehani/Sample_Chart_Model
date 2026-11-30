# Phase 3: finalists = phase-2 val-positive levers combined, 5 seeds each (seed-mean = 5-seed ensemble).
# Selection between A (AdamW) and B (+Muon 1e-4) by mean val loss; test read once for the selected one.
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4"
C="--tf-eval-every 4 --tf-patience 6 --tf-seeds 0 1 2 3 4 --tf-window 100 --tf-crop 0.5 --tf-dim 32 --tf-ema 0.995 --tf-noise 0.2 --tf-wd 0.2"
$R $C --tag g_finA
$R $C --tf-opt muon --tf-muon-lr 1e-4 --tag g_finB
