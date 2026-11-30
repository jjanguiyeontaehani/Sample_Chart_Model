#!/usr/bin/env sh
# ret grid, stream 3
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
G="$PY -X utf8 scripts/grokking.py stock"
$G --target ret --set s4 --years 2 --wd 1.0 --steps 100000 --ckpt-every 10000 --name ret_s4_wd1
$G --target ret --set u64 --years 0 --bs 8192 --wd 1.0 --steps 20000 --ckpt-every 10000 --name ret_u64all_wd1
