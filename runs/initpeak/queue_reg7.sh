#!/usr/bin/env sh
# final ranking: top-3 with 5 seeds (A = leader + eval 8/epoch pat 12, B = leader + 8 heads, C = leader);
# leader = init alpha 0.25, W100, beta2 0.95, lr 1e-4, AdamW wd 0.05, drop 0.1, d64 2L, bs512
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6 --tf-lr 1e-4 --tf-init-scale 0.25 --tf-window 100 --tf-beta2 0.95"
$B --tf-seeds 0 1 2 3 4 --tf-eval-every 8 --tf-patience 12 --tag F_A
$B --tf-seeds 3 4 --tf-heads 8 --tag c_W100_b95_h8
$B --tf-seeds 3 4 --tag c_W100_b95
