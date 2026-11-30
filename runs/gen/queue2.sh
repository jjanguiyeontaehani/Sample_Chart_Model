# Phase 2: seeds 1 2 for phase-1 candidates (seed 0 exists -> resumed), plus lower-lr / finer-eval / short-EMA variants.
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4"
P="--tf-eval-every 4 --tf-patience 6"
S="--tf-seeds 0 1 2"
$R $P $S --tf-crop 0.5 --tag g_crop50
$R $P $S --tf-dim 32 --tag g_d32
$R $P $S --tf-layers 1 --tf-share --tf-loops 2 --tag g_L1x2
$R $P $S --tf-noise 0.2 --tag g_noise20
$R $P $S --tf-wd 0.2 --tag g_wd2
$R $P $S --tf-window 100 --tag g_W100
$R --tf-eval-every 8 --tf-patience 12 $S --tag g_ev8
$R $P $S --tf-ema 0.995 --tag g_ema995
$R $P $S --tf-opt muon --tf-muon-lr 1e-4 --tag g_muon1e4
$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 5e-5 $P $S --tag g_lr5e5
