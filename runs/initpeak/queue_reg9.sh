#!/usr/bin/env sh
# D (alpha 0.25, W147, 8 heads, beta2 0.95, eval 8/epoch pat 12): seeds 3-4 for the final ranking, then W200 / alpha 0.1
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4 --tf-beta2 0.95 --tf-heads 8 --tf-eval-every 8 --tf-patience 12"
# done: $B --tf-seeds 3 4 --tf-init-scale 0.25 --tf-window 147 --tag D_W147_h8_ev8
$B --tf-seeds 0 1 2 --tf-init-scale 0.25 --tf-window 200 --tag E_W200
# not run (time limit 20:00): $B --tf-seeds 0 1 2 --tf-init-scale 0.1 --tf-window 147 --tag E_a0.1_W147
