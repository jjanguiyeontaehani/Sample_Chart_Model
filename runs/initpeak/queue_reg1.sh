#!/usr/bin/env sh
# regular 64-symbol vol TF protocol (W64 d64 2L drop0.1 bs512 lr1e-4, AdamW, eval 4x/epoch, patience 6, 3 folds),
# init variants, seed 0 (baseline = existing g_base_s0__tf). Val first; test later only for the final top settings.
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4 --tf-eval-every 4 --tf-patience 6 --tf-seeds 0"
$R --tf-init-scale 0.5 --tag ip_a0.5
$R --tf-init-scale 0.25 --tag ip_a0.25
$R --tf-head-zero --tag ip_hz
$R --tf-init-scale 0.1 --tag ip_a0.1
$R --tf-res-scale --tag ip_rs
