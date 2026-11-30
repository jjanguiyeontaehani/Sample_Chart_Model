# d: val-best K (64, lr 1.6e-3) -> 5 seeds (adds s3, s4; rewrites the seed-mean run with 5 seeds)
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6 --tf-epochs 60"
$R --tf-grad-accum 64 --tf-lr 1.6e-3 --tf-seeds 0 1 2 3 4 --tag a_k64_lr1.6e-3
echo QUEUE_DONE
