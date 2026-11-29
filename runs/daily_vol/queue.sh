PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
$PY scripts/daily_vol.py run --set orig --methods har_d har harx hgb harnet harnet_x --tag d4
$PY scripts/daily_vol.py run --set universe --methods har_d harx hgb --tag d64
echo DAILY_DONE
