# 실험 결과 색인

전체 표는 `runs/`의 문서에 있고 여기에는 핵심 숫자와 결론만 둔다. 모든 평가는 시간순 split, train 통계만 사용, test는 fold마다 한 번만 본다. 데이터는 Alpaca SIP 1h(4종목 AAPL/GOOGL/QQQ/TQQQ, 2016-01~2026-11).

| 문서 | 내용 |
|---|---|
| [`runs/experiments_sample.md`](../runs/experiments_sample.md) | Transformer 신호 실험, 변동성/레짐/방향 + exog 실험(`scripts/vol_exp.py`) |
| [`runs/risk_results.md`](../runs/risk_results.md) | 리스크 오버레이 walk-forward, HARNet, 64종목 통합, ablation, 판정 |
| [`runs/pooled/report_part1.md`](../runs/pooled/report_part1.md), [`report_part2.md`](../runs/pooled/report_part2.md) | `scripts/pooled_exp.py report` 원표 (spec: `spec_part1.txt`, `spec_part2.txt`) |
| [`runs/pooled/quality.csv`](../runs/pooled/quality.csv) | 64종목 데이터 품질 표 |

`runs/risk/`(`report.md`, `records.jsonl`, `sharpe_tests.json`)와 `runs/vol/results.jsonl`은 git에 없고 `python -m model.risk backtest`, `scripts/vol_exp.py`로 다시 만든다.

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

## 5. 한계 (요약)

비용은 회전당 5/10bp 고정, 슬리피지·차입·세금 없음, test 약 4.4년·3구간이라 ΔSharpe 0.2 정도는 검출하기 어렵다. 정책 선택 기준은 val Sharpe 하나(MDD/Calmar 기준은 미시험), HGB 하이퍼파라미터는 고정, 결정은 하루 1회. 투자 조언이 아니다.
