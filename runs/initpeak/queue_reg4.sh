#!/usr/bin/env sh
# regular protocol, init alpha 0.25, seed 0: optimizer details + vol loss choice (starts after queue_reg3)
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
until [ -f runs/pooled/runs/m_bs1024_s0__tf/f2.json ]; do sleep 30; done
B="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6 --tf-lr 1e-4 --tf-seeds 0 --tf-init-scale 0.25"
$B --tf-beta2 0.95 --tag o_b95
$B --tf-beta2 0.99 --tag o_b99
$B --tf-beta1 0.8 --tag o_b1_08
$B --tf-eps 1e-6 --tag o_eps6
$B --tf-clip 0 --tag o_noclip
$B --tf-clip 0.25 --tag o_clip025
$B --tf-opt muon --tf-muon-lr 1e-4 --tag o_muon
$B --tf-sched linear --tf-warmup 0.02 --tag o_lin
$B --tf-loss qlike --tag l_qlike
$B --tf-loss huber --tf-huber-delta 1.0 --tag l_huber1
$B --tf-loss huber --tf-huber-delta 0.5 --tag l_huber05
