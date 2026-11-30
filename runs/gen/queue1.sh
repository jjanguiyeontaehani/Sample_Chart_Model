# Generalization sweep phase 1: 64-symbol pooled TF vol head, --earnings own, seed 0, 3 folds per variant.
# Protocol "P4": lr 1e-4 W64 d64 2 layers drop 0.1 wd 0.05 bs 512, val evaluated 4x per epoch, patience 6 evals.
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4"
P="--tf-eval-every 4 --tf-patience 6"
# bit-identity of the default path vs the stored baseline (old protocol, fold 0, seed 0)
$R --tf-seeds 0 --only-folds 0 --tag g_repro
$R $P --tf-seeds 0 1 2 3 4 --tag g_base
$R $P --tf-seeds 0 --tf-layers 1 --tag g_L1
$R $P --tf-seeds 0 --tf-layers 1 --tf-share --tf-loops 2 --tag g_L1x2
$R $P --tf-seeds 0 --tf-layers 1 --tf-share --tf-loops 3 --tag g_L1x3
$R $P --tf-seeds 0 --tf-layers 2 --tf-share --tf-loops 2 --tag g_L2x2
$R $P --tf-seeds 0 --tf-ema 0.999 --tag g_ema999
$R $P --tf-seeds 0 --tf-ema 0.9995 --tag g_ema9995
$R $P --tf-seeds 0 --tf-opt muon --tf-muon-lr 3e-4 --tag g_muon3e4
$R $P --tf-seeds 0 --tf-opt muon --tf-muon-lr 1e-3 --tag g_muon1e3
$R $P --tf-seeds 0 --tf-opt muon --tf-muon-lr 3e-3 --tag g_muon3e3
$R $P --tf-seeds 0 --tf-dim 32 --tag g_d32
$R $P --tf-seeds 0 --tf-dim 128 --tag g_d128
$R $P --tf-seeds 0 --tf-drop 0.2 --tag g_drop2
$R $P --tf-seeds 0 --tf-drop 0.3 --tag g_drop3
$R $P --tf-seeds 0 --tf-wd 0.2 --tag g_wd2
$R $P --tf-seeds 0 --tf-wd 0.01 --tag g_wd001
$R $P --tf-seeds 0 --tf-window 32 --tag g_W32
$R $P --tf-seeds 0 --tf-window 100 --tag g_W100
$R $P --tf-seeds 0 --tf-noise 0.05 --tag g_noise05
$R $P --tf-seeds 0 --tf-noise 0.1 --tag g_noise10
$R $P --tf-seeds 0 --tf-noise 0.2 --tag g_noise20
$R $P --tf-seeds 0 --tf-crop 0.5 --tag g_crop50
$R $P --tf-seeds 0 --tf-symdrop 0.1 --tag g_sd10
$R $P --tf-seeds 0 --tf-symdrop 0.3 --tag g_sd30
$R $P --tf-seeds 0 --tf-symdrop 0.5 --tag g_sd50
