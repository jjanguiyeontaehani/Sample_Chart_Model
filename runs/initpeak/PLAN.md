# init-peak / parameter tests: plan and state (branch exp/init-peak)

Owner instruction (2026-12-01 00:44 KST, via coordinator): keep parameter tests running back to back until
**2026-12-01 20:00 KST**; then stop launching, let runs finish or stop at a checkpoint, write the final leaderboard and
Korean summary in docs/experiments.md, commit locally, send worker_done. No 4-symbol setups. u64 = 64 symbols
(s16 only as a fast pre-filter, confirm on u64). Select on validation only; test only for the final top settings.
Status message to the coordinator every ~2 h; local commit every ~2 h; no push/merge/post.

Tools
- `scripts/grokking.py stock ... --out runs/initpeak --no-test --ckpt-every N` (tiny full-batch TF, W16 d32 2L, fold 2,
  train 2 y): init options `--init-scale --head-zero --res-scale --emb-std`, `--sched cosine`, `--test-only` later.
- `scripts/init_peak.py run --spec <spec> --jobs 3` (resumable queue), `analyze` -> runs/initpeak/leaderboard_sweep.md + plots.
- Regular protocol (64 symbols, per-batch, sub-epoch ES, 3 folds): `scripts/pooled_exp.py run --set universe --methods tf
  --earnings own --tf-lr 1e-4 --tf-eval-every 4 --tf-patience 6 --tf-seeds 0 1 2 --tag <tag>` (+ `--tf-init-scale`,
  `--tf-head-zero`, `--tf-res-scale`); default baseline = existing `g_base_s{0..4}__tf` (val via runs/accum/valsum.py).

Stages
1. [running] s16 sweep alpha {1,.5,.25,.1} x lr {1e-3,3e-4,1e-4}, wu100 wd1, 5k steps, vol/sig/ret (spec_stage1.txt).
2. s16 one-factor variants around the stage-1 best and the default: warmup 1000, wd 0.1, head-zero, res-scale, cosine, emb 0.02.
3. u64 confirmation of default vs top-2 per target (full batch 32k, ~110 ms/step).
4. Regular 64-symbol vol TF protocol: best init vs default (3 folds x 3 seeds), val first, test for final top only.
5. Then (owner list): model size (dim/layers/heads/ff), window, dropout, batch size; optimizer (betas, eps, clip, Muon);
   lr schedule shape and warmup; vol loss (MSE/QLIKE/Huber) and target norm; top-3 x 5 seeds final ranking.
