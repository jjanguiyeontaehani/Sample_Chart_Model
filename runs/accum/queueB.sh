# grad_accum K in {4,16,64}: lr grid around sqrt(K) x 1e-4, P4 protocol (val 4x/epoch, patience 6 evals), seed 0, 3 folds
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
R="$PY -X utf8 -W ignore scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-eval-every 4 --tf-patience 6 --tf-epochs 60"
for lr in 2e-4 1e-4 4e-4; do $R --tf-grad-accum 4 --tf-lr $lr --tf-seeds 0 --tag a_k4_lr$lr; done
for lr in 4e-4 2e-4 8e-4; do $R --tf-grad-accum 16 --tf-lr $lr --tf-seeds 0 --tag a_k16_lr$lr; done
for lr in 8e-4 4e-4 1.6e-3; do $R --tf-grad-accum 64 --tf-lr $lr --tf-seeds 0 --tag a_k64_lr$lr; done
