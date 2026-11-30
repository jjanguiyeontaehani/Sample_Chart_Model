PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
# 64-symbol pooled Transformer vol head (GPU window gather), 3 folds x seeds 0 1 2 + seed mean.
# lr 1e-4 = the 4-symbol val-selected vol config (scripts/run_vol_final.sh); 5e-4 = vol_exp default.
$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4 --tag uni_earn_tf_lr1e4
$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tag uni_earn_tf
$PY -X utf8 scripts/pooled_exp.py report --spec runs/pooled/spec_tf.txt --ref "HGB PU earn" \
    --pairs "TF lr1e-4 seed-mean:HAR-X PU earn" "TF lr1e-4 seed-mean:HGB PU earn" "TF lr5e-4 seed-mean:HAR-X PU earn" \
    "TF lr5e-4 seed-mean:HGB PU earn" --out runs/pooled/report_tf.md
