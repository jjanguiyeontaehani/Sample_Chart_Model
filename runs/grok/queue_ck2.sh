#!/usr/bin/env sh
# checkpointed reruns + ret grid, stream 2 (sig_s4_wd1_ck; the ret runs went to queue_ck3.sh)
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
cd "$(dirname "$0")/../.."
G="$PY -X utf8 scripts/grokking.py stock"
$G --target sig --set s4 --years 2 --wd 1.0 --steps 100000 --ckpt-every 10000 --name sig_s4_wd1_ck
