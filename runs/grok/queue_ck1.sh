#!/usr/bin/env sh
# checkpointed reruns (continue later with --resume <name> --steps <new total>) + ret grid, stream 1
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
G="$PY -X utf8 scripts/grokking.py stock"
$G --target vol --set s4 --years 2 --wd 1.0 --steps 100000 --ckpt-every 10000 --name vol_s4_wd1_ck
$G --target ret --set s4 --years 2 --wd 0.0 --steps 30000 --name ret_s4_wd0
$G --target ret --set s4 --years 2 --wd 0.1 --steps 50000 --ckpt-every 10000 --name ret_s4_wd01
$G --target ret --set s16 --years 2 --wd 1.0 --steps 30000 --ckpt-every 10000 --name ret_s16_wd1
