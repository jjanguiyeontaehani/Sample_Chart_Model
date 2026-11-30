#!/usr/bin/env sh
# regular 64-symbol protocol: seeds 1-2 for the init-scale leaders, then lr / wd / warmup around alpha 0.25 (seed 0)
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6"
$B --tf-lr 1e-4 --tf-seeds 1 2 --tf-init-scale 0.25 --tag ip_a0.25
$B --tf-lr 1e-4 --tf-seeds 1 2 --tf-init-scale 0.1 --tag ip_a0.1
$B --tf-lr 1e-4 --tf-seeds 1 2 --tf-init-scale 0.5 --tag ip_a0.5
$B --tf-lr 2e-4 --tf-seeds 0 --tf-init-scale 0.25 --tag ip_a0.25_lr2e-4
$B --tf-lr 5e-5 --tf-seeds 0 --tf-init-scale 0.25 --tag ip_a0.25_lr5e-5
$B --tf-lr 1e-4 --tf-seeds 0 --tf-init-scale 0.25 --tf-wd 0.2 --tag ip_a0.25_wd0.2
$B --tf-lr 1e-4 --tf-seeds 0 --tf-init-scale 0.25 --tf-sched cosine --tf-warmup 0.05 --tf-min-lr-ratio 0.1 --tag ip_a0.25_cos
$B --tf-lr 1e-4 --tf-seeds 0 --tf-init-scale 0.25 --tf-res-scale --tag ip_a0.25_rs
