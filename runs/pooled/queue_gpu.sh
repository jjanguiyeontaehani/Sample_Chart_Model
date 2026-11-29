PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY scripts/pooled_exp.py run"
$R --set universe --methods harnet_x --tag uni
$R --set universe --methods harnet_x --commonality --tag uni_cm
$R --set orig --methods harnet_x --commonality --tag orig_cm
$R --set universe --methods harnet_x --commonality --target-norm symbol --feat-norm symbol --tag uni_cm_ss
$R --set universe --methods harnet_x --commonality --target-norm symbol --tag uni_cm_sn
$R --set universe --methods harnet_x --commonality --feat-norm symbol --tag uni_cm_ns
$R --set orig --train per_symbol --methods harnet_x --commonality --tag orig_ps_cm
$R --set universe --train per_symbol --methods harnet_x --commonality --tag uni_ps_cm
echo GPU_QUEUE_DONE
