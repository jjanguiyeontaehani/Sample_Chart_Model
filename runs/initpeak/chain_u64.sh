#!/usr/bin/env sh
# start the u64 sweep when the s16 stage-1 queue has finished
cd "$(dirname "$0")/../.."
until [ $(ls runs/initpeak/*_s16_*.json 2>/dev/null | wc -l) -ge 36 ]; do sleep 30; done
C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe -X utf8 scripts/init_peak.py run --spec runs/initpeak/spec_u64.txt --jobs 2
