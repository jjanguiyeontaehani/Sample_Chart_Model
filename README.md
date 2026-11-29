# Sample_Chart_Model

시간봉(1h) 차트로 다중 horizon 수익률, 매수/매도 신호(3-class), triple-barrier 결과를 함께 예측하는 Transformer 모델.

## 구성

| 파일 | 역할 |
|---|---|
| `model/model.py` | `ModelConfig`, `TransformerModel`(RoPE, 3개 head), `FocalLoss` |
| `model/preprocessing.py` | 학습·평가·예측이 함께 쓰는 전처리(`read_price_csv` → `prepare_series`)와 train split에서만 fit하는 `Preprocessor` |
| `model/labels.py` | triple-barrier 라벨(`triple_barrier_labels`), notebook에서 옮김 |
| `model/train.py` | Dataset/DataLoader(`load_multiscale_stock_data`), `train_model` |
| `model/evaluate.py` | 시간순 split(purge/embargo), baseline, 지표, backtest, JSONL 로그, checkpoint 저장/로드, 평가 CLI |
| `model/predict.py` | checkpoint로 CSV의 마지막 window를 예측 |
| `parse_chart.ipynb` | yfinance 다운로드, CSV 생성(라벨은 `model/labels.py`에서 import) |

`train.py`는 `from model import ...`를 쓰므로 `model/`이 `sys.path`에 있어야 한다(`model/`에서 실행하거나 `python model/train.py`로 실행).

## 데이터 파이프라인 (P2)

1. CSV에서 `Date`와 원시 OHLCV만 읽는다. CSV에 저장된 지표 열은 쓰지 않는다. 예전 notebook이 warm-up NaN을 bfill(미래 값으로 채움)해서 저장했기 때문이다.
2. 과거 봉만으로 지표를 다시 계산하고, 가격 수준에 의존하지 않는(stationary) feature로 바꾼다. 기본 목록은 `ModelConfig.feature_cols`에 있고, 쓸 수 있는 이름은 `preprocessing.AVAILABLE_FEATURES`에 있다.
   - `log_return`=log(close/prev_close), `open_close`=open/close−1, `sma_k_close`=sma_k/close−1, `upper/lower_band_close`, `bollinger_width_close`=width/close, `rsi_centered`=rsi/100−0.5, `macd*_close`=MACD 계열/close, `log_volume_z`=log(1+volume)의 50봉 rolling z-score. `high_close`, `low_close`는 선택 사항이다.
3. 앞쪽 warm-up 행은 채우지 않고 **삭제**한다(NaN 지표 구간, 최소 `min_warmup_bars`=50). 삭제는 split 전에 하고, `bar_offset`/`get_sample_bar_indices`는 원본 CSV 행 번호를 그대로 돌려준다.
4. split(시간순 또는 cross_symbol)을 나눈 뒤 **train split 행만으로** `Preprocessor`를 fit한다.
   - feature별 mean/std 하나를 모든 symbol에 공통으로 쓴다(global). 이유: feature가 이미 비율·수익률이라 symbol 간 스케일 차이가 작고, symbol별 변동성 차이는 정보로 남겨 두는 편이 낫다. 또 `cross_symbol` 모드에서는 val/test symbol에 train 행이 없어 symbol별 fit이 불가능하다.
   - 스케일된 feature는 ±`feature_clip`(10σ)으로 자른다.
   - val/test 통계는 쓰지 않는다(`tests/test_p2p3.py`에서 검증).

## Target·loss (P3)

- **price head**: `future_offset`(기본 `[1, 3, 7, 14, 30]`)마다 log return `log(close[t+k]/close[t])`를 train std_k로 나눈 값. 출력은 단순 linear이고 exp/clamp가 없다. horizon이 길수록 분산이 커지므로 offset별로 정규화해 모든 horizon이 비슷한 비중으로 학습되게 했다. std로만 나누고 평균은 빼지 않으므로 0은 그대로 persistence를 뜻한다.
- **change head**: `log(tb_return)`(triple-barrier 결과)를 train std로 나눈 값. 출력은 clamp 없는 linear.
- **signal head**: triple-barrier 라벨(−1/0/1). `FocalLoss(gamma=focal_gamma=2.0)`를 쓰고, class weight는 train split의 역빈도로 정한다(`signal_loss_weights=None`). 값을 직접 주면 그대로 쓴다.
- `loss_weights` 기본값은 `[1, 1, 1]`. 세 target이 모두 단위 스케일 근처라서 이 값이면 signal head도 실제로 학습된다. backtest는 학습된 signal head의 argmax를 쓴다.
- 라벨은 target일 뿐 feature로 쓰지 않는다. `recompute_labels=True`(기본)이면 로더가 close에서 `labels.py`로 라벨을 다시 계산하고, CSV의 `labels`/`tb_return` 열은 무시한다(`tb_profit_take`=0.05, `tb_stop_loss`=0.07, `barrier_horizon`=15). 결과를 알 수 없는 series 끝 행은 sample에서 뺀다.
- DataLoader는 train만 `shuffle=True`이다. val/test는 시간순을 유지한다(symbol별 backtest가 시간순에 의존).

## 평가

`evaluate_model`은 모델 출력(정규화 log return)을 `exp(z·std_k)` 가격 비율로 되돌린 뒤 P1 지표를 계산한다. 지표는 persistence(비율 1 = log return 0) 대비 MSE와 skill, drift baseline, 방향 정확도, 3-class/non-hold 분류, 거래비용을 넣은 backtest다. loss는 학습과 같은 정규화 공간 값이고, offset별 `log_skill_score`도 함께 기록한다. 원시 close는 feature가 아니라 batch의 `close_window`로 전달되어 drift baseline과 backtest에만 쓴다.

```sh
python model/evaluate.py --checkpoint checkpoints/xxx.pt --data data/AAPL_1h_....csv --split test
python model/predict.py  --checkpoint checkpoints/xxx.pt --data data/AAPL_1h_....csv
```

## Checkpoint

`save_checkpoint(model, config, path, preprocessor=...)`는 `format_version=2`, weights, config, `feature_cols`, `future_offset`, preprocessor(scaler·target std·class weight·train 평균 비율)를 한 파일에 저장한다. `load_checkpoint`는 `(model, config, preprocessor)`를 돌려준다. 평가와 예측은 저장된 scaler를 그대로 쓰고 다시 fit하지 않는다. P2/P3 이전 checkpoint(raw state_dict, P1 dict)는 입력과 출력 형식이 달라 명확한 오류와 함께 거부한다. 다시 학습해야 한다. `python model/train.py`는 `checkpoints/seed_<seed>_window_<W>.pt`에 저장한다.

## CSV 재생성

필수는 아니다. 로더가 원시 OHLCV에서 feature와 라벨을 다시 계산하므로 기존 CSV를 그대로 쓸 수 있다. 기존 TQQQ CSV에는 notebook 버그(두 barrier가 모두 맞고 pt가 먼저일 때 `/ current_value`가 빠짐)로 `tb_return`에 원시 가격이 들어간 행이 8개 있다. 기본 설정(`recompute_labels=True`)에서는 이 열을 쓰지 않는다. CSV 자체를 고치려면 `parse_chart.ipynb`에서 `symbol`/`resolution`/날짜를 정하고 저장소 루트에서 cell 0 → 2 → 4를 실행한다. cell 4는 `model/labels.py`를 import하고, 이제 지표를 bfill하지 않는다.

## 테스트

학습은 합성 데이터로만 CPU에서 몇 초 동안 돌린다.

```sh
uv venv --python 3.13 <venv> && uv pip install --python <venv> torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python <venv> pytest numpy pandas tensorboard scikit-learn
<venv>/Scripts/python.exe -m pytest tests -q
```

## 남은 일 / 알려진 제약

- daily 입력(`daily_paths`)은 무시한다. 모델 forward가 hourly window(`x[0]`)만 쓰기 때문이다.
- notebook의 파라미터 탐색 점수(`score`)와 `exit(1)` 로직은 손대지 않았다(`trade_count < min_trades`이면 정의되기 전의 `score`를 참조해 NameError가 난다).
- 실제 데이터 학습·검증은 아직 하지 않았다(owner 정책).
