#!/usr/bin/env sh
# stock grokking grid, target sig: fold 2, W16 d32 2 layers, AdamW lr 1e-3 (100-step warmup, then constant), bf16
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
G="$PY -X utf8 scripts/grokking.py stock --target sig"
$G --set s4 --years 2 --wd 1.0 --steps 100000 --name sig_s4_wd1
$G --set s4 --years 2 --wd 0.1 --steps 50000 --name sig_s4_wd01
$G --set s4 --years 2 --wd 0.0 --steps 30000 --name sig_s4_wd0
$G --set s16 --years 2 --wd 1.0 --steps 30000 --name sig_s16_wd1
$G --set u64 --years 0 --bs 8192 --wd 1.0 --steps 20000 --name sig_u64all_wd1
