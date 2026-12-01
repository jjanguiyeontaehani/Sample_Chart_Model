# 실험 결과 색인

전체 표는 `runs/`의 문서에 있고 여기에는 핵심 숫자와 결론만 둔다. 모든 평가는 시간순 split, train 통계만 사용, test는 fold마다 한 번만 본다. 데이터는 Alpaca SIP 1h(4종목 AAPL/GOOGL/QQQ/TQQQ, 2016-01~2026-11).

| 문서 | 내용 |
|---|---|
| [`runs/experiments_sample.md`](../runs/experiments_sample.md) | Transformer 신호 실험, 변동성/레짐/방향 + exog 실험(`scripts/vol_exp.py`) |
| [`runs/risk_results.md`](../runs/risk_results.md) | 리스크 오버레이 walk-forward, HARNet, 64종목 통합, ablation, 판정 |
| [`runs/pooled/report_part1.md`](../runs/pooled/report_part1.md), [`report_part2.md`](../runs/pooled/report_part2.md) | `scripts/pooled_exp.py report` 원표 (spec: `spec_part1.txt`, `spec_part2.txt`) |
| [`runs/pooled/quality.csv`](../runs/pooled/quality.csv) | 64종목 데이터 품질 표 |
| [`runs/risk_v/summary.md`](../runs/risk_v/summary.md) | 리스크 오버레이 변형: 정책 선택 기준(Calmar/MDD), 현금 수익·차입 비용, 봉 단위 리밸런싱 (`runs/risk_v/run.sh`) |
| [`runs/signal_bt/report.md`](../runs/signal_bt/report.md) | 신호 backtest 현실화: 종가 vs t+1 시가 체결, 장벽 보유, 블록 중앙값 임계값 (`scripts/signal_bt.py`) |
| [`runs/daily_vol/report.md`](../runs/daily_vol/report.md) | 일 단위(1/5/20거래일) 변동성 타깃, HAR-daily 기준 (`scripts/daily_vol.py`, `runs/daily_vol/queue.sh`) |
| [`runs/pooled/report_earn.md`](../runs/pooled/report_earn.md) | 종목별 실적일 vs AAPL/GOOGL 대리값, 64종목 통합 (spec: `spec_earn.txt`, `queue_earn.sh`) |
| [`runs/pooled/report_tf.md`](../runs/pooled/report_tf.md) | Transformer 변동성 head 64종목 통합(GPU window gather) vs HAR-X/HGB (spec: `spec_tf.txt`, `queue_tf.sh`) |
| [`runs/gen/report.md`](../runs/gen/report.md) | TF 변동성 head 일반화 개선 비교(8.1) |
| [`runs/accum/report.md`](../runs/accum/report.md) | optimizer step 빈도(batch마다 / K batch / epoch당 1회) 비교(8.2) |

`runs/risk/`(`report.md`, `records.jsonl`, `sharpe_tests.json`), `runs/risk_v/<변형>/`, `runs/daily_vol/<tag>__<method>/`, `runs/signal_bt/records.jsonl`, `runs/vol/results.jsonl`은 git에 없고 위 명령으로 다시 만든다.

## 1. 방향·신호: edge 없음

Transformer(작은 모델, dense loss, symbol/달력 embedding on/off, window 32/64/100)는 4종목 통합 단일 fold(70/15/15)에서 test macro-F1 0.358-0.378, 가격 head의 persistence 대비 skill ≈ 0(+0.012), 전략은 B&H(+59-62%)에 크게 못 미쳤다. 3 fold × 3 seed 최종 설정은 test F1 0.366±0.010, B&H 대비 초과수익 -14.9%±28%p(9번 중 2번 승). 비신경망 baseline(HGB 0.38-0.40, logreg 0.37-0.39, 다수 클래스 0.23)과 비슷하다. exog 특징을 넣어도 방향 edge는 없다. dense loss·embedding의 개별 효과는 이 잡음 안에서 구분되지 않았다.

## 2. 변동성 예측: HAR보다 낫다

test, 4종목 통합, mean±std over 3 fold(expanding walk-forward, test 2022-06~2023-08 / 2023-11~2025-04 / 2025-04~2026-11):

| 예측 | h=7 MSE | h=7 QLIKE | h=30 MSE | h=30 QLIKE |
|---|---|---|---|---|
| EWMA | 0.360±0.061 | 0.631±0.101 | 0.153±0.036 | 0.316±0.074 |
| log-HAR+시간대 | 0.290±0.042 | 0.612±0.091 | 0.136±0.026 | 0.287±0.069 |
| log-HAR-X(같은 exog) | 0.258±0.026 | 0.544±0.070 | 0.117±0.021 | 0.251±0.063 |
| HGB+exog | 0.251±0.022 | 0.585±0.044 | 0.115±0.026 | 0.288±0.081 |
| 앙상블 HGB+log-HAR-X | **0.244±0.025** | **0.535±0.057** | **0.108±0.023** | **0.251±0.065** |

- log-HAR-X가 HGB와 MSE가 거의 같아서(h7 0.258 vs 0.251) ML 이득의 대부분은 모델이 아니라 **exog 특징**(VIX, 시장 ETF, 이벤트)에서 온다. 수준 HAR-X는 log 공간에서 매우 나쁘다.
- Transformer 변동성 head는 HGB+exog보다 나빠서 리스크 레이어에 넣지 않았다.

## 3. HARNet과 64종목 통합 학습

원래 4종목 기준 HARNet(OLS-HAR 초기화 + 잔차망)은 HAR(-X)와 사실상 같다(harnet_x vs HAR-X h7 MSE -0.7% p=0.04, QLIKE -0.4% 유의하지 않음, h30은 +1.2/+2.4% 유의하지 않음). 기존 `ens`(HGB+HAR-X)가 여전히 가장 정확하다. QLIKE 손실은 val에서도 MSE 손실보다 나빠 기본값은 MSE다.

- **64종목 통합 vs 4종목**: 64종목 전체에서는 통합 학습이 종목별 학습보다 확실히 낫다(HAR-X MSE 4-9%, HGB 16-32% 낮음). 통합 HGB가 가장 좋다(HAR-X 대비 h7 -4.9%, h30 -10.3%, p<0.001). 원래 4종목에서는 64종목 통합·공통 특징 모두 HAR-X를 fold 잡음 이상으로 이기지 못했다.
- **종목별 정규화**: 선형 모델에서는 ±1% 이내로 무관, HGB에서는 해롭다(64종목 h30 MSE +8~+14%). 시장 공통 특징은 HAR-X에서만 작게 도움이 됐다(-1.4~-2.2%).
- **종목별 라벨**: 종목 간 클래스 비율을 맞춘다(4종목 장벽 hit 비율 범위 [0.02, 0.53] → [0.11, 0.25]). 통합 라벨의 높은 F1/AUC는 대부분 종목 간 변동성 수준 차이를 맞힌 결과다.
- 실행 시간(RTX 4070 laptop + CPU 32 thread): HARNet 4종목 fold당 약 5-15초, 64종목 통합 fold당 약 70-80초, HGB 64종목 통합 fold당 약 75-100초. 전체 약 1시간.

## 4. 리스크 오버레이: MDD 감소, Sharpe는 B&H와 같음

test 5bp, mean±std over 3 fold, fold마다 val Sharpe로 고른 정책(전체 표: `runs/risk_results.md`):

| 4종목 PORT(동일가중) | Sharpe | CAGR % | MDD % | 평균 노출 |
|---|---|---|---|---|
| B&H | 0.92±0.40 | 27.9±13.8 | 31.8±4.9 | 1.00 |
| EWMA vt | 0.99±0.34 | 16.6±8.7 | 15.8±1.5 | 0.55 |
| HAR vt | 0.99±0.32 | 15.2±5.4 | 15.0±2.4 | 0.52 |
| 앙상블 vt | 0.99±0.35 | 20.3±10.9 | 20.2±2.4 | 0.68 |

- **더 좋은 예측이 Sharpe를 올리지 못했다**: 정책 5종 × 종목 5개의 ΔSharpe 95% CI가 거의 모두 0을 포함한다. 275개 비교 중 p<0.05는 4개이고 모두 앙상블이 더 나쁜 쪽(다중 비교 감안 시 우연 수준). HGB는 노출이 더 자주 움직여(연 회전 8 vs EWMA 1.3) 비용 drag만 커진다. 64종목 실험에서도 약 60개 비교 중 4개만 p<0.05라 배포 기본값(HAR, `DEFAULT_POLICY`)은 바꾸지 않았다.
- **MDD 감소는 대부분 평균 노출을 줄인 결과**다: 같은 변동성의 B&H MDD가 전략 MDD와 거의 같다(타이밍 효과는 작다). PORT MDD 31.8 → 15-20%, TQQQ 56 → 27-38%.
- regime 필터·drawdown brake(combo)는 회전이 커서 비용을 빼면 vt보다 낫지 않고, cap 1.5(레버리지)도 이득이 없었다.
- 고정 기본 정책은 val로만 골랐으므로 fold2 test에서만 깨끗하다: PORT Sharpe 1.38(B&H 1.48), MDD 13.3%(B&H 24.8%), 노출 0.57. TQQQ Sharpe 0.98(B&H 1.01), MDD 29.7%(B&H 52.8%).

### 4.1 선택 기준·현금/차입·봉 단위 리밸런싱 (opt-in, 기본값은 위 결과 그대로)

`python -m model.risk backtest --forecasters ewma har hgb ens --families vt vt15 vt_default` + 아래 옵션, 4종목 PORT test 5bp, mean±std over 3 fold(전체: `runs/risk_v/summary.md`). 옵션 없는 실행(base)은 위 표와 같은 값을 다시 낸다.

| 변형 | HAR vt Sharpe | HAR vt MDD % | 기본 정책(HAR vt_default) Sharpe | CAGR % | MDD % | 노출 | 회전/년 |
|---|---|---|---|---|---|---|---|
| base(val Sharpe, 일 1회, 현금·차입 0) | 0.99±0.32 | 15.0±2.4 | 0.93±0.34 | 13.8±5.9 | 15.2±3.2 | 0.51 | 1.1 |
| `--select calmar` | 0.94±0.32 | 14.7±2.6 | (고정 정책이라 같음) | | | | |
| `--select mdd` | 0.86±0.30 | 15.8±1.9 | (같음) | | | | |
| `--cash-rate 0.03 --borrow-rate 0.05` | 0.89±0.31 | 14.6±2.4 | 0.83±0.33 | 15.5±5.9 | 14.8±3.2 | 0.51 | 1.1 |
| `--rebalance bar` | 0.90±0.33 | 21.3±1.6 | 0.87±0.34 | 13.6±5.6 | 17.4±2.5 | 0.55 | 3.2 |

- **선택 기준**: val Calmar나 val MDD로 골라도 test MDD가 줄지 않았다(HAR vt 15.0 → 14.7 / 15.8%). MDD 기준은 회전이 큰 설정(연 7.5회)을 골라 Sharpe만 0.99 → 0.86으로 떨어졌다. 짧은 val 구간 하나의 MDD는 잡음이 커서 선택 기준으로 쓸모가 없다. 기본값은 Sharpe 유지.
- **현금 수익 3%·차입 5%**: 기본 정책은 평균 노출이 0.51이라 현금 몫 이자로 CAGR이 +1.7%p(13.8 → 15.5%) 오른다. 같은 3%를 무위험 이자율로 빼고 계산한 Sharpe는 0.93 → 0.83이고 B&H도 0.92 → 0.83으로 같이 내려가 **B&H 대비 차이는 그대로**다. cap 1.5(vt15)에서도 HAR은 val에서 작은 k를 골라 노출이 1을 넘지 않았고(vt와 같은 결과) 차입 비용이 생기지 않았다.
- **봉 단위 리밸런싱**: 매 1h 봉 종가에 결정해 다음 봉 시가에 체결하면(일별로 합쳐 평가) 기본 정책 Sharpe 0.93 → 0.87, MDD 15.2 → 17.4%, 회전 1.1 → 3.2/년으로 나빠진다. HAR 예측에 시간대 효과가 있어 하루 안에서 노출이 흔들리고, band·smooth가 봉 단위로 적용되어 덜 걸러진다. EWMA vt만 비슷했다(1.01 vs 0.99). 하루 1회 결정이 기본으로 남는다.
- 고정 기본 정책(`vt_dflt`, 마지막 fold만): base HAR Sharpe 1.38 / MDD 13.3%, 현금·차입 1.27 / 13.1%(B&H 1.48 → 1.38).

## 5. 신호 backtest 현실화 (R5)

`scripts/signal_bt.py`: HGB 3-class 신호 baseline(`scripts/baselines.py`와 같은 특징·purged split), 4종목 × 3 fold, 매수/매도 확률 임계값은 val에서만 고르고 test는 한 번. 5bp/단위 회전, 1h 봉 수익률로 Sharpe 연율화(252×7), 종목 동일가중 평균. 전체: `runs/signal_bt/report.md`.

| 변형 (임계값 선택 / 체결 / 보유) | Sharpe | Sortino | MDD % | 노출 | 회전/년 | 수익 % | B&H 대비 %p | F1 |
|---|---|---|---|---|---|---|---|---|
| B&H (t+1 시가) | 0.78±0.36 | | 34.1±2.4 | 1.00 | | 35.9±28.7 | | |
| 이전 방식: val F1 / 신호 봉 종가 / 신호 | 0.63±0.32 | 0.93±0.49 | 22.2±1.4 | 0.55 | 128 | 24.6±23.6 | -11.3±9.6 | 0.374 |
| val F1 / **t+1 시가** / 신호 | 0.54±0.46 | 0.80±0.70 | 23.8±1.6 | 0.55 | 128 | 21.3±26.0 | -14.6±10.5 | 0.374 |
| val Sharpe / t+1 시가 / 신호 | 0.40±0.59 | 0.64±0.80 | 17.4±6.9 | 0.32 | 9 | 16.4±19.4 | -19.5±21.4 | 0.263 |
| val Sharpe, 4블록 중앙값 / t+1 시가 / 신호 | 0.19±0.77 | 0.35±1.02 | 27.9±8.2 | 0.67 | 10 | 16.2±25.4 | -19.7±16.9 | 0.270 |
| val F1, 4블록 중앙값 / t+1 시가 / 신호 | 0.59±0.32 | 0.89±0.50 | 22.7±2.4 | 0.56 | 151 | 23.4±21.7 | -12.5±8.3 | 0.379 |
| val Sharpe, 4블록 중앙값 / t+1 시가 / **장벽 15봉 보유** | 0.63±0.10 | 1.06±0.18 | 19.3±5.6 | 0.34 | 41 | 17.1±9.2 | -18.8±21.0 | 0.271 |
| val F1, 4블록 중앙값 / t+1 시가 / 장벽 15봉 보유 | 0.81±0.32 | 1.21±0.49 | 27.2±2.7 | 0.75 | 56 | 34.9±19.8 | -1.0±17.8 | 0.379 |

- **t+1 시가 체결은 이전 결과를 낮춘다**: 같은 신호에서 Sharpe 0.63 → 0.54, 수익 -3.3%p. 신호 봉 종가 체결은 신호를 만든 가격으로 거래하는 낙관적 가정이었다. 새 보고서의 기본은 t+1 시가(`backtest_execution="next_open"`)이고 예전 값은 `backtest_same_close_legacy`로 함께 남긴다.
- **임계값 선택**: val Sharpe를 직접 최대화하면 val 한 구간에 과적합한다(test Sharpe 0.40, 블록 중앙값으로 0.19). F1 기준은 블록 중앙값을 써도 거의 같다(0.54 → 0.59). 여러 walk-forward fold의 val을 합치는 방식은 이후 fold의 학습 구간과 겹쳐 누수가 생기므로 구현하지 않았고, 대신 한 val을 시간순 블록으로 나눈 중앙값(`signal_threshold_blocks`)을 넣었다.
- **장벽 보유**(buy 후 `barrier_horizon`=15봉 보유, 라벨 의미와 일치)는 회전을 128 → 56/년으로 줄이고 F1 임계값과 함께 B&H와 비슷한 Sharpe(0.81 vs 0.78)를 낸다. 노출 0.75의 B&H와 구분되지 않는 수준이며 3 fold 잡음 안이다. **방향 edge 없음이라는 결론은 그대로다.**

## 6. 일 단위 변동성 타깃 (1/5/20거래일)

`scripts/daily_vol.py`: `VolForecaster(target_unit='day')`, 타깃 = 다음 d거래일의 1h 수익률 제곱합(밤사이 갭 포함), 하루 마지막 봉에서 하루 1표본, 학습은 d×7봉 purge. fold는 리스크 backtest와 같다. 기준 = 고전 daily HAR(`har_d`: 오늘·5일·22일 평균 RV의 log + 종목 dummy, OLS). test 결정 봉, mean±std over 3 fold, ΔMSE는 test 일별 손실의 paired stationary bootstrap(block 10). 전체: `runs/daily_vol/report.md`.

원래 4종목 평가(기준 4종목 `har_d`):

| 모델 (학습 종목 수) | d1 MSE | d5 MSE | d20 MSE | d1 ΔMSE % [95% CI] | d5 ΔMSE % | d20 ΔMSE % |
|---|---|---|---|---|---|---|
| HAR-daily `har_d` (4) | 0.2910±0.0466 | 0.1276±0.0262 | 0.0708±0.0126 | - | - | - |
| HAR+시간대 `har` (4) | 0.2924±0.0464 | 0.1279±0.0261 | 0.0709±0.0124 | +0.4 [+0.1, +0.9] | +0.2 [-0.2, +0.7] | +0.0 [-0.5, +0.5] |
| HARNet (4) | 0.2923±0.0465 | 0.1278±0.0261 | 0.0706±0.0125 | +0.4 [+0.1, +0.8] | +0.2 [-0.2, +0.6] | -0.3 [-0.9, +0.3] |
| HAR-X (4) | 0.2631±0.0337 | 0.1149±0.0217 | 0.0770±0.0040 | -9.9 [-13.4, -6.1] | -9.9 [-18.1, -1.3] | +5.8 [-7.4, +21.8] |
| HARNet-X (4) | 0.2630±0.0342 | 0.1149±0.0216 | 0.0762±0.0041 | -9.9 [-13.4, -6.2] | -9.9 [-18.1, -1.2] | +4.7 [-8.4, +20.6] |
| HGB (4) | 0.2594±0.0350 | 0.1057±0.0261 | 0.0750±0.0107 | -11.1 [-14.5, -7.4] | -16.9 [-24.1, -9.1] | +4.5 [-8.3, +18.7] |
| HAR-daily (64) | 0.2890±0.0435 | 0.1258±0.0246 | 0.0698±0.0118 | -0.8 [-1.6, -0.1] | -1.5 [-2.6, -0.5] | -1.6 [-2.6, -0.8] |
| HGB 통합 (64) | **0.2565±0.0381** | 0.1080±0.0286 | **0.0649±0.0123** | **-11.9 [-14.9, -8.8]** | -14.9 [-21.1, -8.4] | **-8.5 [-16.2, +0.2]** |

64종목 평가(기준 64종목 `har_d`): HGB 통합 d1/d5/d20 ΔMSE -8.6 [-10.0, -6.9] / -12.2 [-15.1, -9.3] / -12.5 [-15.9, -8.7]%(모두 p<0.001), HAR-X 통합 -2.2 / +0.4 / +6.2%(유의하지 않음).

- 일 단위에서도 1h 봉 결론과 같다: HAR 계열끼리는 차이가 없고(HAR+시간대, HARNet ≈ HAR-daily), 이득은 exog 특징과 HGB에서 온다(d1 -10~-12%, d5 -10~-17%).
- **d20**에서는 4종목으로 학습한 exog 모델이 HAR-daily보다 나쁘거나 같다(+5%, fold 간 편차 큼). 64종목 통합 HGB만 d20에서도 HAR-daily를 이긴다(4종목 평가 -8.5%, 64종목 평가 -12.5%). 긴 horizon일수록 표본 수(하루 1표본)가 부족해 통합 학습이 중요하다.
- QLIKE는 HGB가 MSE보다 덜 좋다(4종목 HGB d1 QLIKE 0.634 vs HAR-daily 0.606). 분산 수준 보정(var_scale)이 train 평균 한 값이라 꼬리에서 어긋난다. 전체 QLIKE는 보고서 표에 있다.
- 일 단위 실행의 64종목 특징은 기존 캐시(AAPL/GOOGL 실적일 대리값)를 썼다. 종목별 실적일을 쓰면 아래 7절처럼 더 좋아질 것으로 추정한다(미실행).

## 7. 종목별 실적일 (64종목)

`python -m data.exog earnings`로 64종목의 yfinance 실적 발표일을 `data/exog/earnings_<SYM>.csv`(git 제외)에 받았다. 개별주 53종목은 모두 2016-01 이전부터 빠짐없이 덮는다(종목당 57-100행, 가장 짧은 META·ABBV도 2016년 이전 시작). 2016-2026 구간에서 발표 간격이 120일을 넘는 곳은 COST(133일)·PEP(139일) 각 1번으로, 한 분기가 빠진 것으로 추정한다. ETF 11종(QQQ TQQQ SPY IWM XLK XLF XLE XLV XLY TLT GLD)은 실적일이 없어 AAPL+GOOGL 대리값을 그대로 쓴다. 장 마감 후(16:00 ET 이후) 발표는 다음 거래일을 반응일로 둔다.

`scripts/pooled_exp.py run --set universe --earnings own`, 64종목 통합, 1h 봉 h=7/30, test mean±std over 3 fold, Δ는 paired bootstrap(전체: `runs/pooled/report_earn.md`):

| 평가 | 모델 | h7 MSE | h7 QLIKE | h30 MSE | h30 QLIKE | ΔMSE h7 / h30 % (대리값 대비) | ΔQLIKE h7 / h30 % |
|---|---|---|---|---|---|---|---|
| 64종목 | HAR-X 대리값 | 0.2699±0.0240 | 0.6722±0.0749 | 0.1436±0.0238 | 0.3696±0.0687 | - | - |
| 64종목 | HAR-X 종목별 | 0.2666±0.0245 | 0.6379±0.0732 | 0.1351±0.0242 | 0.3295±0.0704 | -1.2 / -5.7 (p<0.001) | -5.0 / -10.4 (p<0.001) |
| 64종목 | HGB 대리값 | 0.2552±0.0163 | 0.6369±0.0614 | 0.1272±0.0147 | 0.3306±0.0512 | - | - |
| 64종목 | HGB 종목별 | **0.2404±0.0163** | **0.5311±0.0476** | **0.1127±0.0125** | **0.2680±0.0390** | **-5.7 / -11.4** (p<0.001) | **-16.6 / -18.8** (p<0.001) |
| 원래 4종목 | HGB 대리값 | 0.2541±0.0302 | 0.5619±0.0816 | 0.1110±0.0288 | 0.2470±0.0757 | - | - |
| 원래 4종목 | HGB 종목별 | 0.2473±0.0287 | 0.5342±0.0723 | 0.1073±0.0279 | 0.2367±0.0703 | -2.6 / -3.2 (p=0.001 / 0.03) | -5.0 / -4.1 |

- 종목별 실적일은 지금까지 넣은 특징 중 가장 큰 단일 개선이다. 이득은 모든 fold에서 같은 방향이다(HGB ΔQLIKE per fold -15.9/-18.4/-15.3%). 대리값은 대부분 종목에서 실적 발표 변동성 급등을 설명하지 못했다.
- 오버레이(기본 정책, 64종목 PORT)는 HGB 종목별 Sharpe 1.35±0.45 vs 대리값 1.29±0.41(ΔSharpe +0.06 [+0.01, +0.12], p=0.04), MDD는 7.0%로 같다. 단일 비교라 우연일 수 있고, 4종목 PORT에서는 차이가 없다(+0.03, p=0.56). 배포 기본값(HAR, `DEFAULT_POLICY`)은 그대로 둔다.
- **미리 알 수 있는 날짜만 쓴다는 가정**: yfinance는 실제 발표일을 주며 발표 예정일이 언제 공지됐는지는 없다. 대형주는 보통 2-4주 전에 일정을 공지하므로 `earn_to_next`를 15거래일에서 자른다. 15거래일보다 늦게 공지된 경우(또는 일정이 바뀐 경우)는 약간의 미래 정보가 섞일 수 있다(추정, 검증하지 않음).

## 8. Transformer 변동성 head, 64종목 통합 (GPU window gather)

`model/window_gather.py`의 `WindowGather`는 모든 종목의 스케일된 특징을 GPU 텐서 하나(N×F)에 이어 붙이고, 표본은 window 시작 행(전역 인덱스)으로만 둔다. 배치는 `base[start[:, None] + arange(W)]`로 GPU에서 모은다. window는 종목 경계를 넘지 않고, 결정 시점은 split 구간 안에 있고, 타깃은 split 끝에서 horizon만큼 purge한다. 입력 window는 앞 split의 과거 봉을 볼 수 있다(인과적, 기존 `vol_exp.py`와 같음; `strict=True`면 split 시작 이전도 금지). `vol_exp.py --loader gather`, `pooled_exp.py run --methods tf`에서 쓴다(기본 `--loader index`는 기존과 비트 단위로 같다).

정정: 기존 `vol_exp.py`도 window를 미리 만들지 않았다(종목×봉 텐서를 GPU에 두고 배치마다 (종목, t) 인덱스를 CPU에서 보내 gather). 64종목을 못 돌린 실제 이유는 메모리가 아니라 스크립트가 4종목·자체 특징에 묶여 있었기 때문이다. 모든 window를 미리 만들면 64종목 fold 2에서 약 41 GiB가 필요하다(추정: 약 120만 표본×64×144×4B).

벤치마크(4종목 exog, fold 2, seed 0, 5 epoch, bs 512, RTX 4070 laptop, `torch.cuda.synchronize`로 측정, epoch 2-5 평균):

| loader | train 초/epoch | 표본/초 | GPU peak | 입력 데이터(GPU) | CPU peak | val loss(5 epoch) |
|---|---|---|---|---|---|---|
| index(기존 기본) | 1.62 | 약 32.3k | 639 MB | 25 MB | 1.6 GB | 기준 |
| gather fp32 | 1.57 (-3%) | 약 33.3k | 640 MB | 25 MB | 1.6 GB | 기준과 비트 단위로 같음 |
| 미리 만든 window | 1.57 | 약 33.2k | 2411 MB | 1537 MB | 1.6 GB | 기준과 비트 단위로 같음 |
| gather bf16 | 1.56 | 약 33.4k | 628 MB | 12 MB | 1.6 GB | 차이 ≤3e-4 |
| gather, GPU randperm | 1.56 | 약 33.4k | 640 MB | 25 MB | 1.6 GB | 순서가 달라 다름(seed 고정 시 재현) |
| index / gather, bs 2048 | 1.80 / 1.78 | 약 29k | 1124 MB | 25 MB | 1.6 GB | 서로 같음 |

GPU 연산이 병목이라 loader 차이는 3% 이내다. 64종목에서는 gather base 672 MB(fp32), GPU peak 1.38 GB, CPU peak 4.9 GB(대부분 특징 캐시), 약 33k 표본/초(fold 2: 84만 표본, 25초/epoch)로 4종목과 처리량이 같다.

64종목 통합(`--earnings own`, 3 fold × seed 0/1/2, W64 dim64 2층 drop0.1, bs 512, patience 4), test mean±std(단일 seed 행은 9회, 나머지는 3 fold), Δ는 paired bootstrap(전체: `runs/pooled/report_tf.md`):

| 모델 | h7 MSE | h7 QLIKE | h30 MSE | h30 QLIKE |
|---|---|---|---|---|
| HAR-X | 0.2666±0.0245 | 0.6379±0.0732 | 0.1351±0.0242 | 0.3295±0.0704 |
| HGB | **0.2404±0.0163** | **0.5311±0.0476** | **0.1127±0.0125** | **0.2680±0.0390** |
| TF lr1e-4, 단일 seed(9회: 3 fold×3 seed) | 0.2661±0.0292 | 0.6231±0.0940 | 0.1394±0.0320 | 0.3467±0.0996 |
| TF lr1e-4, 3 seed 평균 예측 | 0.2613±0.0276 | 0.6127±0.0903 | 0.1334±0.0286 | 0.3332±0.0897 |
| TF lr5e-4, 단일 seed(9회) | 0.2838±0.0306 | 0.6815±0.1290 | 0.1578±0.0328 | 0.4118±0.1240 |
| TF lr5e-4, 3 seed 평균 예측 | 0.2713±0.0307 | 0.6518±0.1196 | 0.1456±0.0309 | 0.3827±0.1105 |

- TF(lr1e-4, 3 seed 평균 예측)는 HAR-X보다 h7에서 조금 낫고(ΔMSE -1.8% p=0.04, ΔQLIKE -3.4% p=0.03) h30에서는 같다(-0.9% / +1.8%, 유의하지 않음). HGB보다는 확실히 나쁘다(h7 +9.3% / +16.5%, h30 +20.6% / +27.3%, p<0.001).
- lr 1e-4는 4종목 val로 고른 설정(`scripts/run_vol_final.sh`)이다. 18번 학습 모두 val 최저가 첫 epoch(best_ep 0)이라 그 뒤로는 과적합이다. seed 간 편차가 크다(h30 QLIKE seed별 0.310-0.368). 일반화 개선 실험은 8.1절.
- 오버레이(기본 정책, 64종목 PORT) Sharpe는 HGB와 차이가 없다(ΔSharpe -0.05~+0.01, 모두 p>0.5).

### 8.1 일반화 개선 비교 (branch `exp/generalization`)

같은 데이터·fold·purge(64종목, `--earnings own`, lr 1e-4, bs 512)에서 비교했다. 기준 프로토콜 P4는 val을 epoch당 4번 평가하고 patience 6회(1.5 epoch)로 early stopping한다(예전은 epoch당 1번, patience 4). 선택은 val loss(표준화 MSE, h7+h30)로만 했고, 단일 seed 후보 중 val이 좋은 것만 3 seed로 늘렸다. 최종 후보 A/B는 5 seed로 돌려 val로 B를 골랐다. Δ는 같은 fold·seed끼리 짝지은 test 상대 손실이다(전체 39행: `runs/gen/report.md`, 실행: `runs/gen/queue{1,2,3}.sh`, 표: `scripts/gen_report.py`).

| 변형 | n | h7 MSE | h7 QLIKE | h30 MSE | h30 QLIKE | ΔMSE h7/h30 % (P4 단일 대비) | 개선 셀 | best까지 epoch | 초/fold/seed |
|---|---|---|---|---|---|---|---|---|---|
| HAR-X | 3 | 0.2666±0.0245 | 0.6379±0.0732 | 0.1351±0.0242 | 0.3295±0.0704 | +2.7 / +2.4 | 1/3 | - | - |
| HGB (통합) | 3 | **0.2404±0.0163** | **0.5311±0.0476** | **0.1127±0.0125** | **0.2680±0.0390** | -7.2 / -13.6 | 3/3 | - | - |
| 1. 기존 기준(epoch당 평가), 단일 seed | 9 | 0.2661±0.0292 | 0.6231±0.0940 | 0.1394±0.0320 | 0.3467±0.0996 | +3.1 / +8.8 | 2/9 | 1.00 | 119 |
| 1. P4 기준, 단일 seed | 15 | 0.2569±0.0194 | 0.5988±0.0616 | 0.1250±0.0194 | 0.2973±0.0539 | - | - | 0.52 | 58 |
| 2. 가중치 공유 1층×2(1층 파라미터) | 9 | 0.2561±0.0174 | 0.5945±0.0569 | 0.1242±0.0177 | 0.2946±0.0494 | -0.4 / -1.8 | 6/9 | 0.58 | 60 |
| 2. 1층×3 / 2층×2 (s0) | 3 | 0.2589 / 0.2614 | 0.6058 / 0.6136 | 0.1303 / 0.1306 | 0.3145 / 0.3140 | -0.1 / -0.9, +0.8 / -0.8 | 2/3, 1/3 | 0.58, 0.50 | 87, 110 |
| 3. P4 기준 5 seed 앙상블 | 3 | 0.2524±0.0190 | 0.5894±0.0601 | 0.1198±0.0183 | 0.2854±0.0491 | **-2.7 / -8.9** | 3/3 | - | 5×58 |
| 3. EMA 0.995 | 9 | 0.2578±0.0183 | 0.6007±0.0567 | 0.1262±0.0191 | 0.3020±0.0529 | +0.2 / -0.3 | 6/9 | 0.61 | 62 |
| 3. EMA 0.999 / 0.9995 (s0) | 3 | 0.2597 / 0.2621 | 0.6088 / 0.6134 | 0.1320 / 0.1346 | 0.3293 / 0.3415 | +0.2 / +0.3, +1.2 / +2.2 | 1/3, 0/3 | 1.50, 2.58 | 85, 112 |
| 4. Muon lr 1e-4 | 9 | 0.2558±0.0189 | 0.5972±0.0636 | 0.1252±0.0196 | 0.2993±0.0560 | -0.6 / -1.1 | 6/9 | 0.78 | 71 |
| 4. Muon lr 3e-4 / 1e-3 / 3e-3 (s0) | 3 | 0.2607 / 0.2641 / 0.2707 | 0.6083 / 0.6203 / 0.6281 | 0.1330 / 0.1366 / 0.1418 | 0.3198 / 0.3314 / 0.3469 | +0.5 / +1.1 … +4.4 / +7.9 | 1/3, 0/3, 0/3 | 0.25-0.58 | 58-66 |
| 5. dim 32 | 9 | 0.2553±0.0183 | 0.5982±0.0614 | 0.1234±0.0165 | 0.2965±0.0470 | -0.8 / -2.2 | 5/9 | 0.97 | 46 |
| 5. window 100 | 9 | 0.2555±0.0175 | 0.5931±0.0533 | 0.1239±0.0166 | 0.2926±0.0485 | -0.7 / -1.8 | 7/9 | 0.42 | 115 |
| 5. lr 5e-5 | 9 | 0.2548±0.0200 | 0.5945±0.0645 | 0.1243±0.0197 | 0.2967±0.0543 | -1.0 / -1.9 | 7/9 | 0.89 | 68 |
| 5. wd 0.2 | 9 | 0.2573±0.0191 | 0.6002±0.0619 | 0.1267±0.0202 | 0.3025±0.0568 | -0.0 / -0.1 | 8/9 | 0.50 | 58 |
| 5. 기타 s0(dim 128, drop 0.2/0.3, wd 0.01, W32, val 8회/epoch) | 3-9 | 0.2550-0.2594 | | 0.1236-0.1318 | | -1.6 … +0.2 / -5.7 … +0.2 | | | |
| 6. 입력 노이즈 σ 0.2 | 9 | 0.2565±0.0187 | 0.5960±0.0593 | 0.1259±0.0195 | 0.2988±0.0542 | -0.3 / -0.6 | 7/9 | 0.53 | 60 |
| 6. 랜덤 context crop(L~U[32,64]) | 9 | 0.2548±0.0203 | 0.5956±0.0656 | 0.1245±0.0199 | 0.2987±0.0571 | -1.1 / -1.8 | 8/9 | 0.61 | 53 |
| 6. 종목 dummy dropout 0.1/0.3/0.5 (s0) | 3 | 0.2586-0.2589 | | 0.1301-0.1311 | | -0.2 / -0.5 … -1.0 | 2/3 | 0.58 | 62 |
| 7. 최종 B(W100 crop0.5 d32 EMA0.995 σ0.2 wd0.2 Muon1e-4), 단일 seed | 15 | 0.2538±0.0187 | 0.5942±0.0577 | 0.1208±0.0161 | 0.2873±0.0446 | -1.2 / -3.0 | 11/15 | 1.37 | 108 |
| 7. **최종 B, 5 seed 앙상블** | 3 | 0.2512±0.0194 | 0.5891±0.0585 | 0.1183±0.0165 | 0.2821±0.0447 | -3.1 / -9.9 | 3/3 | - | 5×108 |

(s0 행은 seed 0 하나라 3 fold만이다. "개선 셀"은 h7+h30 MSE가 짝지은 기준보다 낮은 fold×seed 수.)

- **확실히 도움 된 것(fold·seed 잡음 이상, paired bootstrap p<0.001, 3/3 fold)**: (1) early stopping을 epoch 안에서 하는 것. 최적점이 0.5 epoch 근처라 epoch 단위 평가는 이미 과적합한 가중치를 고른다(P4 단일 seed가 기존 3 seed 앙상블과 비슷). (2) seed 앙상블(5 seed): P4 단일 대비 -2.7/-9.4% MSE, -3.4/-11.2% QLIKE. 이 둘로 TF가 HAR-X를 확실히 이긴다(앙상블 h7/h30 MSE -5.6/-12.0%, QLIKE -7.9/-14.4%, p<0.001).
- **작지만 방향이 일관된 것**: 랜덤 context crop, window 100, dim 32, lr 5e-5, Muon(lr 1e-4)이 단일 seed 기준 -0.5~-2% 정도이고 val에서도 좋았다. 다 합친 최종 B는 단일 seed로 -1.2/-3.0%(11/15 셀)이지만, 앙상블끼리 비교하면 기준 앙상블보다 -0.4/-1.4% MSE(p=0.13/0.12)로 **유의하지 않다**. 즉 정규화·증강 이득의 대부분은 앙상블이 이미 얻는 분산 감소와 겹친다. 최종 B는 학습 시간이 약 2배다.
- **도움 안 된 것**: 가중치 공유 looped depth(1층×2는 2층 기준과 같은 성능을 파라미터 절반으로 내지만 더 낫지 않고, ×3·2층×2는 나쁘다), EMA(0.995 중립, 0.999 이상은 best가 늦고 나쁨), 종목 dummy dropout, 입력 노이즈(σ 0.2까지 거의 0), weight decay(0.01-0.2 거의 같음), val 8회/epoch(4회와 같음). Muon은 lr 3e-4 이상에서 빠르게 나빠진다(match_rms_adamw 스케일 기준).
- val과 test 순위가 다르게 나온 단일 seed 행(dim 128, W32는 test가 좋지만 val이 나쁨)은 val 기준으로 고르지 않았다. fold 간 차이(±0.02 MSE)가 변형 간 차이보다 훨씬 크다.
- **여전히 HGB보다 나쁘다**: 최종 B 앙상블 vs HGB h7/h30 MSE +4.6/+5.6%, QLIKE +11.0/+5.7%(p≤0.01). 차이는 기존(+9.3/+20.6%)보다 크게 줄었다.
- 권장: TF를 쓴다면 P4(epoch 안 early stopping) + 5 seed 앙상블을 기본으로 한다. 최종 B 설정은 비용 대비 이득이 유의하지 않아 선택 사항이다. 변동성 예측 기본값은 계속 HGB(또는 HAR-X)다.
- 구현: `scripts/vol_exp.TF`의 옵션(`share`/`loops`, `fit(opt='muon', ema, noise, crop, symdrop, eval_every, wd)`, 기본값은 이전과 비트 단위로 같음, GPU에서 기존 결과 재현 확인), `pooled_exp.py run --methods tf --tf-*` 플래그. Muon은 torch 2.14의 `torch.optim.Muon`(Newton-Schulz 5회, momentum 0.95 nesterov)을 블록 안 2D 행렬(qkv/out/FFN)에만 쓰고 입력 projection·pos·head·norm·bias는 AdamW다. seed 평균 예측의 train 통계를 위해 각 seed의 train 구간 예측을 `f<k>_train.npz`로 저장한다(이전에는 재시작 시 seed 평균 계산이 실패했다).

### 8.2 optimizer step 빈도: batch마다 vs K batch 누적 vs epoch당 1회 (branch `exp/grad-accum`)

원래 코드는 과적합을 줄이려고 epoch 전체 gradient를 모아 epoch당 한 번만 step했다(P0에서 버그로 보고 batch마다 step으로 바꿨음). 이번에는 옛 혼입 요인(RoPE 버그, 층 공유) 없이 그 아이디어만 다시 비교했다. `grad_accum`: 1(기본, batch마다) | K(K batch 누적 후 step) | `"epoch"`(epoch 전체 누적 후 1회). 각 batch loss에 group 안 표본 비율을 곱해 누적 gradient가 group 전체의 평균 gradient와 같다(테스트로 확인). grad clip·EMA·LR schedule은 optimizer step 단위로 센다. `model/train.py`(config `grad_accum`)와 `scripts/vol_exp.TF.fit`/`pooled_exp.py --tf-grad-accum --tf-sched --tf-warmup --tf-min-lr-ratio`에 있고 기본값은 이전과 비트 단위로 같다(GPU에서 per-batch 기준 3 seed×3 fold val 이력 재현 확인).

프로토콜은 8.1과 같다(64종목, `--earnings own`, W64 d64 2층, AdamW 고정 lr, bs 512). lr은 방식마다 val로만 골랐다. K=4/16/64는 seed 0, 3 fold val 평균(K=4: 1e-4 / K=16: 1.6e-3 / K=64: 1.6e-3, 격자 끝이면 한 칸 더 넓힘), epoch 방식은 fold 0 val(1e-3 0.4358, 3e-3 0.4387, 1e-2 0.4385, 3e-2 0.4377 → 1e-3, 최대 200 epoch, epoch당 val 1회, patience 15). 고른 설정을 3 seed(K=64는 val 최고라 5 seed)로 돌리고 test는 그 뒤에 한 번만 봤다. 전체: `runs/accum/report.md`(spec `runs/accum/spec.txt`, 실행 `runs/accum/queue{A,A2,B,B2,D}.sh`, val 요약 `runs/accum/valsum.py`).

| 방식 | n | val | h7 MSE | h7 QLIKE | h30 MSE | h30 QLIKE | ΔMSE h7/h30 % (batch마다 단일 대비) | 개선 셀 | best까지 epoch / step | 초/fold/seed |
|---|---|---|---|---|---|---|---|---|---|---|
| HAR-X | 3 | - | 0.2666±0.0245 | 0.6379±0.0732 | 0.1351±0.0242 | 0.3295±0.0704 | +2.7 / +2.4 | 1/3 | - | - |
| HGB (통합) | 3 | - | **0.2404±0.0163** | **0.5311±0.0476** | **0.1127±0.0125** | **0.2680±0.0390** | -7.2 / -13.6 | 3/3 | - | - |
| a. batch마다(K=1) lr 1e-4, epoch당 val 4회, 단일 | 15 | 0.4406 | 0.2569±0.0194 | 0.5988±0.0616 | 0.1250±0.0194 | 0.2973±0.0539 | - | - | 0.52 / 690 | 58 |
| a. 3 seed 앙상블 | 3 | - | 0.2535±0.0189 | 0.5924±0.0605 | 0.1216±0.0184 | 0.2910±0.0506 | -2.2 / -7.5 | 3/3 | - | 3×58 |
| a. 5 seed 앙상블 | 3 | - | 0.2524±0.0190 | 0.5894±0.0601 | 0.1198±0.0183 | 0.2854±0.0491 | -2.7 / -8.9 | 3/3 | - | 5×58 |
| b. epoch당 1 step(원래 방식) lr 1e-3, 단일 | 9 | 0.4370 | 0.2546±0.0196 | 0.5934±0.0610 | 0.1233±0.0184 | 0.2935±0.0501 | -1.1 / -2.6 | 8/9 | 49 / 49 | 1868 |
| b. 3 seed 앙상블 | 3 | - | 0.2528±0.0197 | 0.5898±0.0611 | 0.1212±0.0184 | 0.2891±0.0497 | -2.5 / -7.9 | 3/3 | - | 3×1868 |
| c. K=4 lr 1e-4, 단일 | 9 | 0.4394 | 0.2569±0.0201 | 0.6010±0.0635 | 0.1258±0.0204 | 0.3030±0.0578 | -0.2 / -0.8 | 6/9 | 1.22 / 419 | 159 |
| c. K=16 lr 1.6e-3, 단일 | 9 | 0.4402 | 0.2553±0.0187 | 0.5952±0.0598 | 0.1232±0.0172 | 0.2941±0.0500 | -0.8 / -2.5 | 6/9 | 0.50 / 43 | 120 |
| c. K=64 lr 1.6e-3, 단일 | 15 | 0.4372 | 0.2564±0.0208 | 0.5980±0.0618 | 0.1235±0.0187 | 0.2932±0.0504 | -0.2 / -1.1 | 10/15 | 1.77 / 38 | 186 |
| d. K=64, 5 seed 앙상블 | 3 | - | 0.2535±0.0205 | 0.5924±0.0608 | 0.1205±0.0183 | 0.2870±0.0483 | -2.3 / -8.4 | 3/3 | - | 5×186 |

(val = early stopping val loss 최솟값, fold×seed 평균. 초/fold/seed는 학습+예측 시간이며 b·c 일부는 GPU를 두 작업이 나눠 쓴 시간이라 단독 실행보다 길다. 단독 실행 기준 epoch 방식은 epoch당 약 17-25초 × 약 65 epoch.)

- **단일 모델로는 epoch당 1 step이 가장 좋다(확인됨)**: batch마다 단일 대비 test MSE -1.1/-2.6%, QLIKE -1.2/-2.7%, 9셀 중 8셀 개선, val도 가장 좋은 축(0.4370 vs 0.4406). best까지 약 49 step(= 49 epoch)이고 그 뒤로는 천천히 나빠진다. 즉 noise 없는 full-batch step이 단일 모델의 seed 분산을 줄여 준다. K=16/64도 비슷한 방향이지만 더 작다(K=4는 차이 없음).
- **앙상블끼리는 차이가 없다(확인됨)**: 같은 seed 수끼리 짝지은 bootstrap에서 epoch 방식 3 seed 앙상블 vs batch마다 3 seed 앙상블 ΔMSE h7/h30 -0.2%/-0.2%(p=0.38/0.72), K=64 5 seed 앙상블 vs batch마다 5 seed 앙상블 +0.5%/+0.7%(p=0.10/0.29). seed 앙상블이 이미 얻는 분산 감소와 겹친다(8.1의 정규화·증강과 같은 결론).
- **비용**: epoch 방식은 fold·seed당 약 30분으로 batch마다(약 1분)의 약 30배다. 같은 시간이면 batch마다 앙상블 seed를 훨씬 많이 돌릴 수 있다.
- **HGB와의 차이는 그대로다**: 가장 좋은 TF 앙상블도 HGB보다 h7/h30 MSE +5~9%, QLIKE +7~12%(p≤0.001).
- **4종목 신호 Transformer(원래 아이디어를 쓰던 설정, `runs/experiments_sample.md`의 final_w32_wf: W32 d64 1층 drop0.3 bs64, signal loss만, 3 fold)**: batch마다(3 seed, 기존 결과 그대로 재현) val 목표 1.0839 / val F1 0.374 / test F1 0.366±0.011 / test B&H 대비 초과수익 -18.1%±26%p. epoch당 1 step(seed 1개, 최대 300 epoch, cosine)은 lr 3e-3이 val 목표로 선택됨(1.0807, lr 1e-3은 1.0853): test F1 0.357±0.028, 초과수익 -28.6%±34%p, best까지 16-69 step, 학습 시간 약 5배. 신호 쪽에서도 epoch당 1 step의 이득은 보이지 않는다(방향 edge 자체가 없음, 1절). 로그: `runs/accum/sig_{pb,ep_lr3e-3,ep_lr1e-3}.log`, 실행 `runs/accum/queueC.sh`.
- **권장**: 기본값은 batch마다 step + epoch 안 early stopping + seed 앙상블로 유지한다. 단일 모델만 쓸 수 있다면 `grad_accum="epoch"`(lr 1e-3, epoch마다 val, patience 15)이 조금 더 안정적이지만 시간이 약 30배라 K=16/64(lr 1.6e-3)가 비용 대비 낫다. 원래 코드의 "epoch당 1 step"은 단일 모델 과적합을 실제로 줄였지만(추정: 그래서 소유자가 효과를 봤음), 앙상블을 쓰면 남는 이득은 잡음 수준이다.

### 8.3 grokking (지연 일반화) 시험 — 보류 중 (branch `exp/grokking`)

작은 Transformer(2층 d32, W16)를 강한 weight decay, full batch, 고정 lr 1e-3으로 최대 100k step 학습했다. early stopping은 쓰지 않았고 val은 log 간격으로 봤다(`scripts/grokking.py`, 전체 결과는 `runs/grok/report.md`).

- **대조군 modular addition(a+b mod 97)은 grokking을 재현했다(확인됨)**: train 30%·wd 1.0에서 152 step에 외우고 26,886 step에 val acc 0.99. 50%에서는 207 → 2,647 step. wd 0이면 30k step까지 val acc 0.29에 머문다.
- **주식 4종목(fold 2, train 2년, 일봉 결정 시점)에서는 지연 일반화가 없다(확인됨, 이 설정 한정)**: vol은 약 180 step에 외운다. val은 초기 최소 0.62(step 83-86) → 암기 뒤 약 1.05 → 후반 0.70-0.76까지만 회복하고, 이 회복은 wd 0에서도 생긴다. sig(삼중 장벽 k=0.5)는 val CE가 암기 뒤 폭발하고 회복하지 않는다. 늦은 모델의 test는 초기 best보다 나쁘다(vol MSE 0.385 vs 0.320, 같은 행 HGB 0.307, 기존 HGB 0.274).
- **보류 사유와 남은 일**: 소유자 결정으로 초기 val 봉우리를 줄이는 init/lr 설정을 먼저 한다. 16·64종목 run, `ret`(미래 log 수익률) 격자, 300k step 연장이 남았다. `vol_s4_wd1_ck`, `sig_s4_wd1_ck`, `ret_s4_wd1`은 30k step 체크포인트(`checkpoints/grok/<name>/last.pt`)에서 멈췄다. 같은 인자에 `--resume <name> --steps 300000`을 붙이면 이어서 돈다. 예: `python scripts/grokking.py stock --target vol --set s4 --years 2 --wd 1.0 --steps 300000 --ckpt-every 10000 --name vol_s4_wd1_ck --resume vol_s4_wd1_ck`. 인자나 데이터 fingerprint가 다르면 실패한다. 재개 결과가 끊지 않은 학습과 같은지 CPU 테스트와 GPU에서 확인했다.

### 8.4 초기화·학습 파라미터 테스트 (branch `exp/init-peak`)

소유자 요청: 암기 직후 val loss가 치솟는 "초기 봉우리"를 줄이는 설정을 찾고, 정규 64종목 프로토콜에서 파라미터를 더 찾는다. 4종목 설정은 쓰지 않았다. 선택은 val로만 했고 test는 최종 후보 5개에서 한 번만 봤다. 전체 표는 `runs/initpeak/leaderboard.md`.

- **봉우리는 init·lr로 없앨 수 없다(확인됨)**: 작은 full-batch TF(64종목, vol/sig/ret, 3 seed)에서 init 배율 α(1/0.5/0.25/0.1), lr(1e-3/3e-4/1e-4), warmup 100/1000, wd 0.1/1, head zero-init, 잔차 scale, cosine을 바꿔 봤다. 최적점(약 50-150 step) 뒤 val 상승은 모든 설정에 남는다. 작은 init(α 0.1-0.25)은 최적점을 조금 낮춘다(ret 0.836 vs 0.851, sig 1.085 vs 1.089, vol은 잡음 수준). lr을 낮추면 봉우리가 오히려 늦고 높다.
- **정규 프로토콜에서는 작은 init이 단일 모델을 낫게 한다(확인됨)**: α 0.25(모든 2차원 이상 가중치 ×0.25, pos 제외)로 3 seed val MSE h7/h30이 0.2413/0.1170 → 0.2387/0.1148, QLIKE h7이 0.564 → 0.548이다. 같이 효과가 있는 것은 긴 window(W100-147), AdamW β2 0.95, 8 head, val 8회/epoch(patience 12)였다. 크기, dropout, wd, lr, batch, clip, eps, Muon, schedule, Huber/QLIKE 손실은 차이가 없거나 나빴다.
- **최종(5 seed, test 1회)**: D = α 0.25 + W147 + 8 head + β2 0.95 + val 8회/epoch. 단일 모델 test MSE h7/h30이 0.2569/0.1250 → 0.2525/0.1202, seed 표준편차는 약 절반이다(s0끼리 -2.6%/-8.0%, p<0.001). 5 seed 앙상블끼리는 MSE -0.6%/-1.7%(p>0.2), QLIKE -2.2%/-3.2%(p=0.003/0.05)로 이득이 작다. W100 변형(A·B)의 앙상블도 비슷하다(QLIKE -2.6 ~ -4.0%, p<0.001). 여전히 통합 HGB보다 MSE +4.4%/+5.3% 나쁘다(기본 앙상블은 +5.1%/+7.1%).
- **권장**: TF를 쓸 때 `--tf-init-scale 0.25 --tf-beta2 0.95 --tf-window 100`(+ `--tf-heads 8 --tf-eval-every 8 --tf-patience 12`)을 쓴다. 단일 모델에서 이득이 확실하고, 앙상블에서는 QLIKE가 조금 좋아진다. W147은 val이 가장 좋지만 test는 W100과 같고 비용이 약 1.5배다. W200·α 0.15는 끝난 fold에서 D보다 낫지 않았다. 변동성 기본 모델은 계속 HGB다.
- 구현(모두 opt-in, 기본값은 비트 단위로 같음, 테스트로 확인): `model/init_scale.py`, `scripts/vol_exp.TF`(init_scale·head_zero·res_scale·ff·attn_drop, fit의 betas·eps·clip·loss·linear schedule), `pooled_exp.py --tf-*` 플래그, `scripts/init_peak.py`(재개 가능한 병렬 queue와 val leaderboard), `scripts/reg_board.py`(정규 프로토콜 seed 평균 val/test 표).

## 9. 한계 (요약)

비용은 회전당 5/10bp 고정, 슬리피지·세금 없음(현금 수익·차입 비용은 옵션, 기본 0), test 약 4.4년·3구간이라 ΔSharpe 0.2 정도는 검출하기 어렵다. 정책 선택 기준은 val Sharpe가 기본이고 Calmar/MDD 기준은 test에서 나아지지 않았다. HGB 하이퍼파라미터는 고정. Transformer 변동성 head는 64종목에서 epoch 안 early stopping + seed 앙상블로 HAR-X를 이기지만 여전히 HGB보다 나쁘고, 약 0.5 epoch 뒤 과적합한다(8.1절). epoch당 1 step(원래 방식)은 단일 모델만 조금 낫고 앙상블에서는 차이가 없다(8.2절). 투자 조언이 아니다.
