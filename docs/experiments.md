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
- lr 1e-4는 4종목 val로 고른 설정(`scripts/run_vol_final.sh`)이다. 18번 학습 모두 val 최저가 첫 epoch(best_ep 0)이라 그 뒤로는 과적합이다. seed 간 편차가 크다(h30 QLIKE seed별 0.310-0.368). 일반화 개선(정규화, 앙상블 등)은 후속 과제다.
- 오버레이(기본 정책, 64종목 PORT) Sharpe는 HGB와 차이가 없다(ΔSharpe -0.05~+0.01, 모두 p>0.5).

## 9. 한계 (요약)

비용은 회전당 5/10bp 고정, 슬리피지·세금 없음(현금 수익·차입 비용은 옵션, 기본 0), test 약 4.4년·3구간이라 ΔSharpe 0.2 정도는 검출하기 어렵다. 정책 선택 기준은 val Sharpe가 기본이고 Calmar/MDD 기준은 test에서 나아지지 않았다. HGB 하이퍼파라미터는 고정. Transformer 변동성 head는 64종목에서도 HGB보다 나쁘고 첫 epoch 뒤 과적합한다(8절). 투자 조언이 아니다.
