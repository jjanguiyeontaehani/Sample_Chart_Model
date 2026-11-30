#!/usr/bin/env sh
# regular protocol, alpha 0.25: seeds 1-2 for the single-seed leaders + combination (runs in parallel with reg4)
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6 --tf-lr 1e-4 --tf-init-scale 0.25"
$B --tf-seeds 1 2 --tf-window 100 --tag m_W100
$B --tf-seeds 1 2 --tf-beta2 0.95 --tag o_b95
$B --tf-seeds 0 1 2 --tf-window 100 --tf-beta2 0.95 --tag c_W100_b95
$B --tf-seeds 1 2 --tf-window 32 --tag m_W32
$B --tf-seeds 1 2 --tf-heads 8 --tag m_h8
$B --tf-seeds 0 1 2 --tf-window 100 --tf-beta2 0.95 --tf-heads 8 --tag c_W100_b95_h8
