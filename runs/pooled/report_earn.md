# HARNet + pooled universe (walk-forward test, mean±std over 3 folds)

## Forecast accuracy on orig (4 symbols, pooled bars)

| model | h7 MSE | h7 QLIKE | h30 MSE | h30 QLIKE |
|---|---|---|---|---|
| HAR-X PU | 0.2609±0.0374 | 0.5613±0.0893 | 0.1198±0.0317 | 0.2743±0.0930 |
| HAR-X PU earn | 0.2591±0.0378 | 0.5539±0.0905 | 0.1182±0.0335 | 0.2693±0.0991 |
| HGB PU | 0.2541±0.0302 | 0.5619±0.0816 | 0.1110±0.0288 | 0.2470±0.0757 |
| HGB PU earn | 0.2473±0.0287 | 0.5342±0.0723 | 0.1073±0.0279 | 0.2367±0.0703 |

### Relative loss vs reference (orig; paired stationary bootstrap over test days, block 10)

| model | ref | h | ΔMSE % [95% CI] p | ΔQLIKE % [95% CI] p | per-fold ΔQLIKE % |
|---|---|---|---|---|---|
| HAR-X PU earn | HAR-X PU | 7 | -0.6 [-1.5, +0.2] 0.136 | -1.2 [-2.5, +0.1] 0.075 | -2.1 -2.0 -0.1 |
| HAR-X PU earn | HAR-X PU | 30 | -1.0 [-4.8, +2.9] 0.599 | -1.4 [-6.6, +4.0] 0.606 | -4.5 -6.0 +2.5 |
| HGB PU earn | HGB PU | 7 | -2.6 [-4.3, -1.2] 0.001 | -5.0 [-8.8, -1.5] 0.008 | -3.5 -6.0 -4.9 |
| HGB PU earn | HGB PU | 30 | -3.2 [-6.2, -0.4] 0.032 | -4.1 [-8.6, +0.2] 0.071 | -2.4 -6.1 -2.9 |

### Overlay, recommended default policy (vt cap1 h30 k0.6 band0.2 smooth0.5, 5bp) on orig

| model | PORT Sharpe | PORT MDD % | PORT expo | mean per-symbol Sharpe | mean per-symbol MDD % | ΔSharpe PORT vs HGB PU [95% CI] p |
|---|---|---|---|---|---|---|
| B&H | 0.92±0.40 | 31.8±4.9 | 1.00 | 0.83±0.32 | 33.6±2.6 | - |
| HAR-X PU | 0.85±0.31 | 16.0±2.6 | 0.51 | 0.79±0.27 | 17.6±3.1 | -0.063 [-0.21, +0.09] 0.436 |
| HAR-X PU earn | 0.91±0.32 | 16.5±2.5 | 0.52 | 0.83±0.28 | 18.2±2.8 | -0.005 [-0.16, +0.15] 0.958 |
| HGB PU | 0.91±0.27 | 15.4±1.8 | 0.52 | 0.80±0.23 | 17.1±1.5 | - |
| HGB PU earn | 0.93±0.31 | 15.4±2.0 | 0.51 | 0.82±0.26 | 17.1±1.6 | +0.030 [-0.07, +0.13] 0.557 |

## Forecast accuracy on universe (64 symbols, pooled bars)

| model | h7 MSE | h7 QLIKE | h30 MSE | h30 QLIKE |
|---|---|---|---|---|
| HAR-X PU | 0.2699±0.0240 | 0.6722±0.0749 | 0.1436±0.0238 | 0.3696±0.0687 |
| HAR-X PU earn | 0.2666±0.0245 | 0.6379±0.0732 | 0.1351±0.0242 | 0.3295±0.0704 |
| HGB PU | 0.2552±0.0163 | 0.6369±0.0614 | 0.1272±0.0147 | 0.3306±0.0512 |
| HGB PU earn | 0.2404±0.0163 | 0.5311±0.0476 | 0.1127±0.0125 | 0.2680±0.0390 |

### Relative loss vs reference (universe; paired stationary bootstrap over test days, block 10)

| model | ref | h | ΔMSE % [95% CI] p | ΔQLIKE % [95% CI] p | per-fold ΔQLIKE % |
|---|---|---|---|---|---|
| HAR-X PU earn | HAR-X PU | 7 | -1.2 [-1.6, -0.7] 0.000 | -5.0 [-6.0, -4.1] 0.000 | -5.5 -5.8 -4.1 |
| HAR-X PU earn | HAR-X PU | 30 | -5.7 [-7.8, -3.6] 0.000 | -10.4 [-13.5, -7.1] 0.000 | -13.5 -13.6 -6.7 |
| HGB PU earn | HGB PU | 7 | -5.7 [-6.8, -4.7] 0.000 | -16.6 [-19.6, -13.6] 0.000 | -15.9 -18.4 -15.3 |
| HGB PU earn | HGB PU | 30 | -11.4 [-13.5, -9.3] 0.000 | -18.8 [-22.5, -15.1] 0.000 | -18.9 -20.8 -16.7 |

### Overlay, recommended default policy (vt cap1 h30 k0.6 band0.2 smooth0.5, 5bp) on universe

| model | PORT Sharpe | PORT MDD % | PORT expo | mean per-symbol Sharpe | mean per-symbol MDD % | ΔSharpe PORT vs HGB PU [95% CI] p |
|---|---|---|---|---|---|---|
| B&H | 1.28±0.43 | 14.8±4.2 | 1.00 | 0.66±0.12 | 26.7±2.1 | - |
| HAR-X PU | 1.26±0.29 | 7.1±1.1 | 0.52 | 0.62±0.08 | 14.3±2.9 | +0.000 [-0.14, +0.13] 0.998 |
| HAR-X PU earn | 1.28±0.27 | 7.3±1.1 | 0.52 | 0.63±0.06 | 14.2±2.7 | +0.014 [-0.12, +0.15] 0.834 |
| HGB PU | 1.29±0.41 | 7.0±1.8 | 0.52 | 0.61±0.12 | 14.3±1.9 | - |
| HGB PU earn | 1.35±0.45 | 7.0±2.0 | 0.52 | 0.64±0.14 | 13.8±1.6 | +0.060 [+0.01, +0.12] 0.039 |

