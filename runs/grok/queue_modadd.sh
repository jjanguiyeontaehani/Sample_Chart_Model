#!/usr/bin/env sh
# modular addition control (a+b mod 97), 1 layer d128, AdamW lr 1e-3, full batch
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
$PY -X utf8 scripts/grokking.py modadd --name ma_f30_wd1 --frac 0.3 --wd 1.0 --steps 100000 --stop-after 5000
$PY -X utf8 scripts/grokking.py modadd --name ma_f50_wd1 --frac 0.5 --wd 1.0 --steps 100000 --stop-after 5000
$PY -X utf8 scripts/grokking.py modadd --name ma_f30_wd0 --frac 0.3 --wd 0.0 --steps 30000
