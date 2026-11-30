# K grid: extend lr at the edge, then seeds 0-2 for each K's val-best lr
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6 --tf-epochs 60"
$R --tf-grad-accum 64 --tf-lr 3.2e-3 --tf-seeds 0 --tag a_k64_lr3.2e-3
$R --tf-grad-accum 16 --tf-lr 1.6e-3 --tf-seeds 0 --tag a_k16_lr1.6e-3
for K in 4 16 64; do
  best=$($PY runs/accum/pick.py $(ls runs/pooled/runs | grep "^a_k${K}_lr.*_s0__tf$"))
  lr=${best#a_k${K}_lr}; lr=${lr%_s0__tf}; echo "picked K$K lr $lr"
  $R --tf-grad-accum $K --tf-lr $lr --tf-seeds 0 1 2 --tag a_k${K}_lr$lr
done
