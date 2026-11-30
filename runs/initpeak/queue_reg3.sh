#!/usr/bin/env sh
# regular protocol, init alpha 0.25, seed 0: model size / window / dropout / batch size grid (starts after queue_reg2)
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
until [ -f runs/pooled/runs/ip_a0.25_rs_s0__tf/f2.json ]; do sleep 30; done
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6 --tf-lr 1e-4 --tf-seeds 0 --tf-init-scale 0.25"
$B --tf-dim 32 --tag m_d32
$B --tf-dim 128 --tag m_d128
$B --tf-layers 1 --tag m_L1
$B --tf-layers 3 --tag m_L3
$B --tf-heads 2 --tag m_h2
$B --tf-heads 8 --tag m_h8
$B --tf-ff 4 --tag m_ff4
$B --tf-window 32 --tag m_W32
$B --tf-window 100 --tag m_W100
$B --tf-drop 0.0 --tag m_drop0
$B --tf-drop 0.2 --tag m_drop2
$B --tf-attn-drop 0.0 --tag m_adrop0
$B --tf-bs 256 --tag m_bs256
$B --tf-bs 1024 --tf-lr 2e-4 --tag m_bs1024
