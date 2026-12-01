#!/usr/bin/env sh
# regular protocol: local search around the leader (alpha 0.25, W100, beta2 0.95), seed 0
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6 --tf-seeds 0 --tf-beta2 0.95"
$B --tf-lr 1e-4 --tf-init-scale 0.25 --tf-window 147 --tag n_W147
$B --tf-lr 1e-4 --tf-init-scale 0.1 --tf-window 100 --tag n_a0.1
$B --tf-lr 1e-4 --tf-init-scale 0.5 --tf-window 100 --tag n_a0.5
$B --tf-lr 5e-5 --tf-init-scale 0.25 --tf-window 100 --tag n_lr5e-5
$B --tf-lr 2e-4 --tf-init-scale 0.25 --tf-window 100 --tag n_lr2e-4
$B --tf-lr 1e-4 --tf-init-scale 0.25 --tf-window 100 --tf-drop 0.2 --tag n_drop2
$B --tf-lr 1e-4 --tf-init-scale 0.25 --tf-window 100 --tf-layers 3 --tag n_L3
$B --tf-lr 1e-4 --tf-init-scale 0.25 --tf-window 100 --tf-eval-every 8 --tf-patience 12 --tag n_ev8
$B --tf-lr 1e-4 --tf-init-scale 0.25 --tf-window 100 --tf-dim 96 --tag n_d96
