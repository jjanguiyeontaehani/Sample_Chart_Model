#!/usr/bin/env sh
# exploration around D (W147, 8 heads, beta2 0.95, eval 8/epoch pat 12): alpha 0.15, lr 7e-5; seeds 0-1, val only
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-beta2 0.95 --tf-heads 8 --tf-eval-every 8 --tf-patience 12 --tf-window 147 --tf-seeds 0 1"
$B --tf-lr 1e-4 --tf-init-scale 0.15 --tag E_a0.15_W147
# not run (time limit 20:00): $B --tf-lr 7e-5 --tf-init-scale 0.25 --tag E_lr7e-5_W147
