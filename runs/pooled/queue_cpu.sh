PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY scripts/pooled_exp.py run"
$R --set universe --methods ewma har harx hgb --tag uni
$R --set universe --methods harx hgb --commonality --tag uni_cm
$R --set orig --methods harx hgb --commonality --tag orig_cm
$R --set universe --methods harx hgb --commonality --target-norm symbol --feat-norm symbol --tag uni_cm_ss
$R --set universe --methods harx hgb --commonality --target-norm symbol --tag uni_cm_sn
$R --set universe --methods harx hgb --commonality --feat-norm symbol --tag uni_cm_ns
$R --set universe --train per_symbol --methods harx hgb --tag uni_ps
$R --set universe --train per_symbol --methods harx hgb --commonality --tag uni_ps_cm
$R --set orig --train per_symbol --methods harx hgb --commonality --tag orig_ps_cm
echo CPU_QUEUE_DONE
