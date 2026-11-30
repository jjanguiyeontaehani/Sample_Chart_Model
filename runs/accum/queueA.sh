# grad_accum="epoch" (owner's original: one full-epoch mean-gradient step per epoch), lr screen on fold 0 (val only)
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-grad-accum epoch --tf-epochs 200 --tf-patience 15"
for lr in 3e-3 1e-2 1e-3; do $R --tf-lr $lr --tf-seeds 0 --only-folds 0 --tag a_ep_lr$lr; done
