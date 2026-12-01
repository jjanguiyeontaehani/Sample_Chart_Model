#!/usr/bin/env sh
# exploration in parallel with the final ranking: leader + W147 + 8 heads + eval 8/epoch, seeds 0-2
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4 --tf-init-scale 0.25 --tf-beta2 0.95"
$B --tf-seeds 0 1 2 --tf-window 147 --tf-heads 8 --tf-eval-every 8 --tf-patience 12 --tag D_W147_h8_ev8
$B --tf-seeds 0 1 2 --tf-window 100 --tf-heads 8 --tf-eval-every 8 --tf-patience 12 --tag D_W100_h8_ev8
