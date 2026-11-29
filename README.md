# Sample_Chart_Model

1시간봉(1h) 주가 차트 window를 입력으로 받아 세 가지를 동시에 예측하는 Transformer(RoPE, 3개 head)다.

- **price head**: horizon(`future_offset`, 기본 1·3·7·14·30봉)별 log return `log(close[t+k]/close[t])`
- **signal head**: triple-barrier 라벨 3-class(−1 매도 / 0 보유 / 1 매수)
- **change head**: triple-barrier 결과 수익률 `log(tb_return)`

> **상태**: P0~P4 수정(RoPE, 시간순 split, stationary feature, train-only scaler, log-return target, 평가 체계) 이후 **실데이터 학습은 한 번도 하지 않았다.** 아래 "알려진 제약" 참고.

## 데이터 흐름

```
data/*.csv (Date, open, high, low, close, volume [+ 예전 지표 열, 무시])
   │ preprocessing.read_price_csv
   ▼
원시 OHLCV ──► 과거 봉만으로 지표 재계산 ──► stationary feature 변환 ──► warm-up 행 삭제(채우지 않음)
   │                                                       (preprocessing.prepare_series)
   │ labels.triple_barrier_labels(close)  → signal / tb_return target (recompute_labels=True)
   ▼
시간순 split: train | purge/embargo | val | purge/embargo | test      (evaluate.compute_chronological_splits)
   │
   ├─ train 행만으로 Preprocessor.fit: feature mean/std, offset별 target std, 클래스 가중치
   ▼
Dataset/DataLoader (train만 shuffle) ──► TransformerModel ──► loss(MSE + Focal + MSE) ──► train_model
   │                                                                     │
   │                                                          save_checkpoint (weights+config+Preprocessor)
   ▼                                                                     ▼
evaluate_model: persistence/drift baseline 대비 skill, 방향 정확도, 3-class 지표, 거래비용 backtest
   └─► runs/metrics.jsonl (한 줄 = 한 번의 평가)          predict.py: 마지막 window 예측
```

세부 규칙(요약):
- CSV의 지표 열은 쓰지 않는다(예전 notebook이 warm-up NaN을 미래 값으로 bfill했음). 원시 OHLCV에서 다시 계산한다.
- feature는 가격 수준에 의존하지 않는 비율/수익률이다. 이름 목록은 `preprocessing.AVAILABLE_FEATURES`, 기본값은 `configs/default.toml`의 `feature_cols`.
- 정규화 통계는 **train split만** 사용한다. val/test 통계는 쓰지 않는다. 스케일러는 symbol 공통(global)이다.
- price target은 offset별 train std로 나눈 log return(평균은 빼지 않음 → 0 = persistence). 출력은 clamp 없는 linear.
- signal loss는 FocalLoss(γ=2), 클래스 가중치는 train 역빈도(`signal_loss_weights=None`).
- 평가는 모델 출력을 `exp(z·std_k)` 가격 비율로 되돌려 persistence(비율 1) 대비 MSE/skill을 계산한다.

## 파일 구성

| 경로 | 역할 |
|---|---|
| `model/model.py` | `ModelConfig`(모든 설정의 기본값), `load_config`, `TransformerModel`, `FocalLoss` |
| `model/preprocessing.py` | `read_price_csv`, `prepare_series`, train에서만 fit하는 `Preprocessor` |
| `model/labels.py` | triple-barrier 라벨(`triple_barrier_labels`) |
| `model/train.py` | `load_multiscale_stock_data`, `train_model`, 학습 CLI(`main`) |
| `model/evaluate.py` | split(purge/embargo), baseline, 지표, backtest, JSONL 로그, checkpoint 저장/로드, 평가 CLI |
| `model/predict.py` | checkpoint로 CSV 마지막 window 예측 |
| `configs/default.toml` | 모든 설정 필드의 기본값과 설명 |
| `parse_chart.ipynb` | CSV 생성 notebook(아래 참고) |
| `tests/` | pytest 스위트(합성 데이터, CPU) |
| `scripts/test.ps1`, `scripts/test.sh` | 테스트 실행 래퍼 |

코드는 설치되는 패키지가 아니라 `model/` 안의 모듈이다(`from model import ...`가 `model/model.py`를 가리킴). 그래서 `python model/train.py`처럼 스크립트로 실행하거나, pytest가 `pythonpath = ["model"]`로 잡아 준다.

## 환경 설정

Python ≥ 3.13. 저장소 루트에서 uv로 가상환경을 만든다(기존 `.venv`가 깨져 있으면 지우고 새로 만든다).

```sh
uv venv --python 3.13 .venv
# CPU 전용 torch (GPU면 이 줄 대신 해당 CUDA index를 지정)
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r pyproject.toml --extra dev
# notebook도 쓸 때: 위 줄 끝에 --extra notebook
```

의존성은 `pyproject.toml` 한 곳에서만 관리한다(`requirements.txt` 없음). 최소 버전은 테스트에 사용한 버전이다: torch 2.15, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, tensorboard 2.21, pytest 9.2. Linux/macOS는 `.venv/bin/python`을 쓴다.

## 테스트

```sh
.venv/Scripts/python.exe -m pytest                  # 저장소 루트에서. CPU, 약 10초
pwsh scripts/test.ps1 [pytest 인자]                  # 같은 일을 CUDA를 숨기고 실행 (sh scripts/test.sh도 있음)
.venv/Scripts/python.exe -m pytest -m "not slow"    # slow 마커 제외(현재 slow 테스트는 없음)
```

`tests/test_smoke_pipeline.py`가 합성 CSV로 학습(1 epoch) → checkpoint → 로드 → `evaluate.py` → `predict.py`를 끝까지 돌린다. 실데이터는 쓰지 않는다.

## 설정

기본값은 코드(`ModelConfig`)에 있고, 실험별 값은 설정 파일과 CLI로 바꾼다. 전체 필드 설명은 **`configs/default.toml`** 한 곳에 있다(테스트가 코드 기본값과 일치하는지 검사한다).

우선순위: `ModelConfig` 기본값 < `--config` 파일(.toml/.json) < `--set key=value` < `--epoch/--device/--seed/--checkpoint-path`. 알 수 없는 키는 오류다.

## 학습 (명령만; 실데이터 학습은 아직 안 돌렸다)

```sh
python model/train.py --data data/AAPL_1h_2023-08-15_2025-08-14.csv data/GOOGL_1h_2023-08-15_2025-08-14.csv \
    --config configs/my_experiment.toml --set epoch=50 --device cuda
```

- `--data`: 시간봉 CSV 하나 이상. `chronological`(기본)이면 파일마다 시간순으로 train/val/test를 나눈다. `split_mode=cross_symbol`이면 정확히 3개(train, valid, test).
- 산출물(모두 git 제외): checkpoint `checkpoints/seed_<seed>_window_<W>.pt`, TensorBoard `logs/seed_<seed>/window_<W>/`, 평가 로그 `runs/metrics.jsonl`, 곡선 요약 `runs/performance.txt`, scaler 사본 `preprocessed_data/preprocessor.json`.

## 평가·예측

```sh
python model/evaluate.py --checkpoint checkpoints/xxx.pt --data data/AAPL_1h_....csv --split test
python model/predict.py  --checkpoint checkpoints/xxx.pt --data data/AAPL_1h_....csv
```

평가와 예측은 checkpoint에 저장된 scaler를 그대로 쓰고 다시 fit하지 않는다. checkpoint는 `format_version=2`(weights, config, feature_cols, future_offset, Preprocessor)이며, 이전 형식(`.pth`, raw state_dict, P1 dict)은 입력·출력 형식이 달라 명확한 오류와 함께 거부한다. 다시 학습해야 한다.

**지표·로그 위치**: `runs/metrics.jsonl`. 한 줄이 JSON 한 개이며 `timestamp, git_commit, seed, split_mode, split_name, config, n_samples, loss, per_offset, aggregate, baselines, classification, backtest`(+`metadata.checkpoint_path`)를 담는다. 평가 CLI에서는 `--no-log`로 끈다.

## CSV 생성: `parse_chart.ipynb`

로더가 원시 OHLCV에서 feature와 라벨을 다시 계산하므로 **기존 CSV를 그대로 써도 된다.** notebook은 CSV를 새로 받거나 라벨 파라미터를 탐색할 때만 쓴다(`--extra notebook` 필요).

- cell 0: import. `model/labels.py`의 `triple_barrier_labels`를 import한다(저장소 루트에서 실행해야 `model/`을 찾는다).
- cell 1: `symbol`/`resolution`/`from_date`/`to_date` 지정.
- cell 2: yfinance 다운로드 → 지표 계산(bfill 없음) → `data/{symbol}_{resolution}_{from}_{to}.csv` 저장.
- cell 3: 차트 그림(선택).
- cell 4: 라벨 파라미터(pt/sl/horizon) 점수 탐색 후 CSV에 `labels`, `tb_return` 열을 추가해 다시 저장.

CSV 재생성: 저장소 루트에서 notebook을 열고 cell 1 값을 정한 뒤 cell 0 → 1 → 2 → 4 순서로 실행한다.

기존 `TQQQ_1h_2023-08-15_2025-08-14.csv`는 예전 notebook 버그(두 barrier가 모두 맞고 pt가 먼저일 때 `/ current_value` 누락)로 `tb_return` 8행에 원시 가격이 들어 있다. 기본 설정(`recompute_labels=True`)은 이 열을 쓰지 않아 영향이 없다. 파일 자체를 고치려면 위 방법으로 재생성한다. notebook cell 4의 점수 탐색은 `trade_count < min_trades`일 때 정의되기 전의 `score`를 참조하던 버그를 `continue`로 고쳤다.

## 알려진 제약 / 아직 검증하지 않은 것

- **실데이터 학습·평가를 한 번도 하지 않았다.** 테스트는 합성 데이터의 동작(누수 없음, 왕복 변환, 1 step 갱신, 끝까지 도는 파이프라인)만 확인한다. 성능·과적합·backtest 수익은 미검증이다.
- 예전 checkpoint(`.pth`)는 호환되지 않는다(RoPE 수정, layer별 가중치, 입출력 형식 변경). 재학습 필요.
- `daily_paths`는 무시한다(모델은 hourly window만 사용).
- `reinit_percent`는 예약 필드로 아직 쓰이지 않는다. `val_clip_range`는 기본 0(끔).
- symbol 공통 scaler를 쓴다. symbol별 scaler와의 비교는 하지 않았다.
- `data/`의 `TQQQ_... copy.csv`는 중복 파일이다(건드리지 않음).
- GPU 경로와 장시간 학습은 테스트하지 않았다(테스트는 CPU 전용).
