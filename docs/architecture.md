# 구조: 데이터 흐름과 모델

README의 [프로젝트 구조](../README.md#프로젝트-구조)를 보충하는 문서다. 기본값의 정본은 `configs/default.toml`과 `model/model.py`의 `ModelConfig`다.

## 1. 데이터 흐름

```
fetch (data/fetch_alpaca.py, data/exog.py)
   └─► data/alpaca/*.csv (Date, open, high, low, close, volume), data/exog/
            │ preprocessing.read_price_csv
            ▼
원시 OHLCV ─► 과거 봉만으로 지표 재계산 ─► stationary feature ─► warm-up 행 삭제(채우지 않음)   [preprocessing.prepare_series]
            │ labels.triple_barrier_labels (변동성 장벽) → signal / tb_return target
            ▼
시간순 split: train | purge/embargo | val | purge/embargo | test                                  [evaluate.compute_chronological_splits]
            │
            ├─ train 행만으로 Preprocessor.fit: feature mean/std, offset별 target std, 클래스 가중치, symbol vocab
            ▼
┌ 신호 모델 ─────────────────────────────────────────┐   ┌ 리스크 레이어 ───────────────────────────────────┐
│ DeviceWindowLoader → TransformerModel(causal)      │   │ VolForecaster (ewma/har/harx/hgb/ens/harnet*)    │
│ → train_model (val 목표 loss: best/early stopping) │   │ → RiskOverlay (목표 노출) → t+1 시가 backtest     │
│ → val에서 신호 임계값 → val·test 평가 → checkpoint │   │ → runs/risk/ (walk-forward 비교, 배포용 fit/predict)│
└────────────────────────────────────────────────────┘   └──────────────────────────────────────────────────┘
            ▼                                                        ▼
evaluate.py: persistence/drift baseline 대비 skill, 방향 정확도, 3-class 지표, 거래비용 backtest → runs/metrics.jsonl
predict.py : checkpoint로 CSV 마지막 window 예측 (+ `--risk-model`로 리스크 레이어 노출 추가)
```

공통 규칙:
- CSV의 예전 지표 열은 쓰지 않는다(예전 notebook이 warm-up NaN을 미래 값으로 bfill했음). 원시 OHLCV에서 다시 계산한다.
- feature는 가격 수준에 의존하지 않는 비율/수익률이다(`preprocessing.AVAILABLE_FEATURES`, 기본 목록은 `configs/default.toml`의 `feature_cols`).
- 정규화 통계는 **train split만** 쓴다. 스케일러는 symbol 공통(global)이다.
- price target은 offset별 train std로 나눈 log return(평균을 빼지 않음 → 0 = persistence). 출력은 clamp 없는 linear. 평가는 `exp(z·std_k)` 가격 비율로 되돌려 persistence(비율 1) 대비 MSE/skill을 계산한다.

## 2. 라벨과 신호

- triple-barrier 장벽: 익절/손절 = `k × σ_t × √barrier_horizon`(k=`tb_vol_k_pt`/`tb_vol_k_sl`=1.0). σ_t는 t 봉까지(포함)의 과거 `tb_vol_window`(50)개 log return 표준편차라 미래 값을 쓰지 않는다. 고정 비율(5%/7%)은 `barrier_mode="fixed"`.
- 클래스 불균형 보정은 하나만 쓴다: 가중 CE(`focal_gamma=0`) + train split의 sqrt 역빈도 가중치(`class_weight_mode="sqrt_inv_freq"`). focal은 `focal_gamma>0`으로 켠다(가중치와 함께 쓰면 소수 클래스를 이중으로 키운다).
- 신호→포지션: argmax 대신 val에서 고른 확률 임계값 `[t_sell, t_buy]`(`signal_threshold_mode="val_f1"`: val 3-class macro F1 최대, 0.20~0.95 / 0.05 격자). p_buy ≥ t_buy 이고 p_buy ≥ p_sell이면 매수, 아니고 p_sell ≥ t_sell이면 매도, 나머지 보유. 값은 checkpoint config의 `signal_thresholds`에 저장되어 `evaluate.py`·`predict.py`가 그대로 쓴다. `"val_return"`은 val(종가 체결) backtest 순수익 최대, `"val_sharpe"`는 val backtest Sharpe 최대, `"none"`은 argmax. `signal_threshold_blocks=N`(>1)이면 val을 종목마다 시간순 N블록으로 나눠 블록별 최적값의 좌표별 중앙값을 쓴다.
- 신호 backtest(`evaluate.signal_backtest`): long-only, t 봉 종가에 결정하고 기본은 **t+1 봉 시가 체결**(`backtest_execution="next_open"`; 종가→시가 갭은 이전 포지션, 시가→종가는 새 포지션, 비용은 시가에서 |Δ포지션|×`transaction_cost`). `"same_close"`는 예전 방식(신호 봉 종가 체결, 낙관적)이며 `evaluate_model` 결과에 `backtest_same_close_legacy`로 항상 함께 남는다. `backtest_hold="barrier"`는 buy 후 `barrier_horizon`봉 보유 뒤 청산(sell 무시, 보유 중 buy는 기간 연장). 지표: 총수익, B&H(같은 체결) 대비 초과, Sharpe·Sortino(1h 봉, 252×7 연율화), MDD, 평균 노출, 연 회전. CSV에 `open`이 없으면 종가 체결로 바꾸고 `execution_fallback_no_open=True`를 남긴다.
- 기본 라벨(k=1.0)의 클래스 분포(sell/hold/buy, %): AAPL 21.6/56.1/22.3, GOOGL 21.4/53.5/25.1, TQQQ 22.3/52.9/24.8, QQQ 22.4/52.0/25.6. 고정 5%/7%는 hold가 AAPL 94.6%, GOOGL 93.0%, TQQQ 65.8%라 쓸모가 없었다.

## 3. Transformer (checkpoint format 3)

세 head를 동시에 학습한다: price(horizon `future_offset`=1·3·7·14·30봉별 `log(close[t+k]/close[t])`), signal(triple-barrier 3-class), change(`log(tb_return)`). 기본 크기는 dim 128 / ff 256 / 2층 / head 4 / dropout 0.2, 약 0.28M 파라미터.

- **causal**: 위치 t의 출력은 t 이하 봉만 본다. attention은 SDPA `is_causal=True`, 입력 embedding은 왼쪽만 padding하는 `CausalConv1d(k=3)`. `tests/test_arch_causal.py`가 t+1 이후 입력을 바꿔도 t 이하 출력이 그대로인지 검사한다.
- **dense loss**(`dense_loss=true`): 학습 때 window의 모든 위치에서 세 head를 학습한다. target 정의와 train std 정규화는 마지막 위치와 같다. 조각 밖으로 나가는 target(price는 `t+k`, signal/change는 `t+barrier_horizon`)과 NaN 라벨, `min_context`(16) 미만 위치는 mask한다. val 목표(early stopping)·평가·predict·임계값·클래스 가중치는 **마지막 위치만** 쓰므로 train loss(dense)와 val loss는 직접 비교할 수 없다.
- **patching**(`patch_len`, 기본 1=끔): `patch_len`봉을 Linear로 한 token으로 묶는다. `window_size`의 약수여야 한다.
- **symbol embedding**(`use_symbol_embedding`): ticker key(파일명 첫 `_` 앞, 대문자)를 train split에서 모은 vocab으로 id화한다. id 0 = UNK, 학습 중 `symbol_dropout`(0.1) 확률로 UNK로 바꾼다.
- **달력 feature**(`use_time_features`): 세션 내 봉 순번(23에서 자름)·요일 embedding, 이전 봉과의 간격 `log1p(시간)` Linear. t와 t−1의 timestamp만 쓴다.
- **checkpoint**: `format_version=3`(weights, config(symbol_vocab 포함), feature_cols, future_offset, Preprocessor, model_flags). format 2(양방향 attention·대칭 conv), `.pth`, raw state_dict는 명확한 오류로 거부한다.

학습 규칙: AdamW lr 3e-4, weight decay 0.05(bias·norm 0), 5% warmup 후 cosine(1e-5까지), grad clip 1.0. epoch마다 val에서 학습 목표와 같은 가중 multitask loss를 계산해 가장 낮은 epoch의 가중치를 보관하고 `early_stopping_patience`(15) 동안 개선이 없으면 멈춘다. 끝나면 best 가중치로 val·test를 각 1회만 평가한다. `amp="auto"`는 CUDA에서만 bf16 autocast. `DeviceWindowLoader`가 데이터를 device에 한 번 올리고 batch마다 index로 window를 gather한다.

`walk_forward_folds=K`의 fold j는 시계열 앞쪽 `1 − (K−1−j)·test_ratio` 비율만 써서 같은 split 규칙을 적용한다. run이 2개 이상이면 checkpoint·TensorBoard 경로에 `_seed<s>_fold<f>`가 붙고 `metrics.jsonl`에 `record_type="aggregate"` 줄이 추가된다.

## 4. 리스크 레이어 (`model/risk.py`)

변동성 예측으로 종목별 목표 노출(0~cap)을 계산한다.

- `VolForecaster`: 미래 log 실현변동성 `log√Σr²`(h=7봉=1거래일, h=30봉)을 예측한다. 방법: `ewma`(hl 35봉), `har`(log-HAR+시간대), `harx`(+exog 열, OLS), `harx_lvl`(분산 수준 HAR-X), `hgb`(base+exog HGB), `ens`(hgb·harx 평균), 그리고 opt-in `harnet`/`harnet_x`/`ens2`/`har_d`(일 단위 전용). `fit(frames, train_end)`는 타깃 구간이 `train_end` 앞에서 끝나는 표본만 쓰고, train 통계와 설정을 `save/load`(pickle + 읽기용 `.json`)로 저장한다.
- `RiskOverlay` + `OverlayConfig`: 정책 `vt`(목표변동성 = k × train 중앙값 예측변동성), `regime`(train 3분위 기준 high/mid 구간에서 노출 축소), `combo`, `bh`. 공통 규칙은 EMA 평활(`smooth`), no-trade band(`band`), 최소 노출(`floor`), 상한(`cap`), drawdown brake.
- 체결: 하루 마지막 1h 봉 종가에서 결정, **다음 거래일 시가에 체결**. 밤사이 갭은 이전 노출로, 시가→종가는 새 노출로 받고 비용은 시가에서 |Δ노출| × bp. opt-in(`backtest` 옵션, 기본값이면 기존과 같음): `--rebalance bar`(매 봉 결정·다음 봉 시가 체결, 지표와 bootstrap은 일별로 합친 수익률), `--cash-rate`/`--borrow-rate`(연율, 기간마다 `max(1-노출,0)`에 현금 이자, `max(노출-1,0)`에 차입 비용; 현금 이자율은 Sharpe/Sortino의 무위험 이자율), `--select sharpe|calmar|mdd|sortino`(정책 격자와 배포 기본값을 고르는 val 기준), `--families`.
- 일 단위 타깃(opt-in `VolForecaster(target_unit='day')`): horizon을 거래일 수로 읽고 타깃은 다음 d거래일의 1h 수익률 제곱합(밤사이 갭 포함, `future_logvol_days`), 학습·통계는 하루 마지막 봉 표본만, purge는 d×7봉. `daily_har_features`(오늘·5일·22일 평균 RV)를 특징에 붙이고 `har_d`는 이것만 쓰는 고전 daily HAR이다.
- 기본값: `DEFAULT_POLICY`(vt, cap 1.0, h=30, k=0.6, band 0.2, smooth 0.5, floor 0, DD brake 없음), `DEFAULT_METHOD='har'`. 성과가 같으면 더 단순하고 회전이 낮은 HAR을 택했다(변동성 수치 자체는 앙상블/HGB가 더 정확). k는 성과 변수라기보다 위험 예산이다.
- `predict`는 정책의 경로 의존 상태(평활, band, drawdown)를 최근 252거래일 재생으로 만들고, exog 캐시가 가격 데이터보다 오래되면 `warning`을 붙인다.
- HARNet(`model/harnet.py`): OLS로 맞춘 log-HAR(-X)를 선형층 초기값으로 쓰고 잔차망 출력층을 0으로 초기화해 step 0이 HAR(-X)와 같다. 기본 손실은 MSE(`harnet_params={'loss': 'qlike'}`로 변경). 조기 종료는 walk-forward의 val로 한다.
- 종목별 정규화(`target_norm='symbol'`, `feat_norm='symbol'`), 시장 공통 특징(`commonality=True`: 64종목 횡단면 평균 log-RV, 표준편차, SPY log-RV), 종목별 라벨(`model/pooled.py`)은 모두 opt-in이며 기본 출력은 변경 전과 같다(`tests/test_additivity.py`).
