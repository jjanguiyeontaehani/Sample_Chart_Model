# Sample_Chart_Model 실험표 (Alpaca 4종목 통합, seed 218, 단일 fold 70/15/15; 선택은 val 기준)
| run | 설정 | best ep | val F1 | test F1 | test 가격 skill AGG | test 전략 vs B&H |
|---|---|---|---|---|---|---|
| baseline_100ep | 기본(dim128, 2L, w100) | 1 (16에서 중단) | 0.349 | 0.372 | +0.013 | +10.4% vs +59.1% |
| small_all | dim64 1L do0.3 wd0.1 lr1e-4 w64 | 2 | 0.353 | 0.358 | +0.012 | +21.0% vs +61.9% |
| small_sig | + loss_weights [0,1,0] | 3 | 0.377 | 0.378 | -2.56 | +8.4% vs +61.9% |
| small_sig_nodense | + dense_loss=false | 3 | 0.360 | 0.377 | -1.57 | -9.8% vs +61.9% |
| small_sig_noemb | + symbol/time embedding off | 3 | 0.367 | 0.375 | -0.72 | +13.0% vs +61.9% |
| small_sig_w32 | + window 32 (val F1 최고로 선정) | 4 | 0.378 | 0.369 | n/a(가격 head 꺼짐) | +104% vs +87% |
| final_w32_wf (3fold×3seed) | 위와 동일 | 4-6 | 0.374±0.015 | 0.366±0.010 | - | B&H 대비 초과 -14.9%±28%p, 2/9 승 |
비교(scripts/baselines.py, 같은 fold): HGB test macro-F1 fold1 0.382, fold2 0.400 / logreg 0.37-0.39 / majority 0.23.
