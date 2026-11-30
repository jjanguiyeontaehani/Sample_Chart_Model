# epoch mode: extend lr screen (fold 0), pick lr on fold-0 val, then 3 folds x seeds 0-2
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
until [ $(grep -c "__tf\] fold" runs/accum/queueA.log) -ge 3 ]; do sleep 30; done
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-grad-accum epoch --tf-epochs 200 --tf-patience 15"
$R --tf-lr 3e-2 --tf-seeds 0 --only-folds 0 --tag a_ep_lr3e-2
best=$($PY runs/accum/pick.py a_ep_lr1e-3_s0__tf a_ep_lr3e-3_s0__tf a_ep_lr1e-2_s0__tf a_ep_lr3e-2_s0__tf)
lr=${best#a_ep_lr}; lr=${lr%_s0__tf}; echo "picked epoch lr $lr"
$R --tf-lr $lr --tf-seeds 0 1 2 --tag a_ep_lr$lr
