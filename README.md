# Sample_Chart_Model

1시간봉(1h) 주가 차트 window를 입력으로 받아 세 가지를 동시에 예측하는 causal Transformer(RoPE, 3개 head)다.

- **price head**: horizon(`future_offset`, 기본 1·3·7·14·30봉)별 log return `log(close[t+k]/close[t])`
- **signal head**: triple-barrier 라벨 3-class(−1 매도 / 0 보유 / 1 매수)
- **change head**: triple-barrier 결과 수익률 `log(tb_return)`

> **상태**: P0~P5 수정, 2차 개선(best checkpoint·early stopping, 작은 모델, warmup+cosine, 변동성 장벽 라벨, val 임계값 신호, 다중 seed·walk-forward, SDPA·device loader), 3차 구조 변경(causal attention·causal conv, 모든 위치 dense loss, symbol·달력 embedding) 이후에도 **실데이터 학습은 한 번도 하지 않았다.** 아래 "알려진 제약" 참고.

## 데이터 흐름

```
data/*.csv (Date, open, high, low, close, volume [+ 예전 지표 열, 무시])
   │ preprocessing.read_price_csv
   ▼
원시 OHLCV ──► 과거 봉만으로 지표 재계산 ──► stationary feature 변환 ──► warm-up 행 삭제(채우지 않음)
   │                                                       (preprocessing.prepare_series)
   │ labels.triple_barrier_labels(close, 변동성 장벽)  → signal / tb_return target (recompute_labels=True)
   ▼
시간순 split: train | purge/embargo | val | purge/embargo | test      (evaluate.compute_chronological_splits)
   │
   ├─ train 행만으로 Preprocessor.fit: feature mean/std, offset별 target std, 클래스 가중치
   ├─ train split symbol로 symbol vocab(config.symbol_vocab, 모르는 symbol = UNK 0)
   ▼
DeviceWindowLoader (데이터를 device에 한 번 올리고 index로 window gather, train만 shuffle·dense target)
   ▼
TransformerModel(causal) ──► loss(MSE + 가중 CE + MSE; train은 모든 위치, val은 마지막 위치)
   ──► train_model (epoch마다 val 목표 loss → best 가중치 / early stopping)
   │                                                                     │
   │                             best 가중치로: val에서 신호 임계값 선택 → val·test 평가 각 1회 → save_checkpoint
   ▼                                                                     ▼
evaluate_model: persistence/drift baseline 대비 skill, 방향 정확도, 3-class 지표, 거래비용 backtest
   └─► runs/metrics.jsonl (한 줄 = 한 번의 평가, 다중 run이면 평균±표준편차 record 추가)   predict.py: 마지막 window 예측
```

세부 규칙(요약):
- CSV의 지표 열은 쓰지 않는다(예전 notebook이 warm-up NaN을 미래 값으로 bfill했음). 원시 OHLCV에서 다시 계산한다.
- feature는 가격 수준에 의존하지 않는 비율/수익률이다. 이름 목록은 `preprocessing.AVAILABLE_FEATURES`, 기본값은 `configs/default.toml`의 `feature_cols`.
- 정규화 통계는 **train split만** 사용한다. val/test 통계는 쓰지 않는다. 스케일러는 symbol 공통(global)이다.
- price target은 offset별 train std로 나눈 log return(평균은 빼지 않음 → 0 = persistence). 출력은 clamp 없는 linear.
- triple-barrier 장벽 기본값은 변동성 배수: 익절/손절 = `k × σ_t × √barrier_horizon`(k=`tb_vol_k_pt`/`tb_vol_k_sl`=1.0). σ_t는 t 봉까지(포함)의 과거 `tb_vol_window`(50)개 log return 표준편차라 미래 값을 쓰지 않는다. 예전 고정 비율(5%/7%)은 `barrier_mode="fixed"`.
- 클래스 불균형 보정은 하나만 쓴다: 가중 CE(`focal_gamma=0`) + train split의 sqrt 역빈도 가중치(`class_weight_mode="sqrt_inv_freq"`). 예전처럼 역빈도 가중치와 focal γ=2를 함께 쓰면 소수 클래스를 이중으로 키운다. focal은 `focal_gamma>0`, 다른 가중치는 `class_weight_mode`/`signal_loss_weights`로 고른다.
- 신호→포지션: argmax 대신 val split에서 고른 확률 임계값 `[t_sell, t_buy]`를 쓴다(`signal_threshold_mode="val_f1"`: val 3-class macro F1 최대, 0.20~0.95 / 0.05 간격 격자). p_buy ≥ t_buy 이고 p_buy ≥ p_sell 이면 매수, 아니고 p_sell ≥ t_sell 이면 매도, 나머지는 보유. 고른 값은 checkpoint config의 `signal_thresholds`에 저장되어 evaluate.py·predict.py가 그대로 쓴다. `"val_return"`은 val backtest 순수익 최대, `"none"`은 argmax(또는 직접 준 값).
- 평가는 모델 출력을 `exp(z·std_k)` 가격 비율로 되돌려 persistence(비율 1) 대비 MSE/skill을 계산한다.

### 모델 구조 (checkpoint format 3)
- **causal**: 위치 t의 출력은 t 이하 봉만 본다. attention은 SDPA `is_causal=True`, 입력 embedding은 왼쪽만 padding하는 `CausalConv1d(k=3)`(예전 `padding=1` conv는 다음 봉과 오른쪽 0-padding을 봤다). `tests/test_arch_causal.py`가 t+1 이후 입력(feature·달력)을 바꿔도 t 이하 출력이 그대로인지 검사한다.
- **dense loss**(`dense_loss=true`): 학습 때 window의 모든 위치 t에서 세 head를 학습한다. target은 마지막 위치와 같은 정의·같은 train std 정규화(price: `log(close[t+k]/close[t])`, signal/change: t의 triple-barrier 라벨/결과). split 조각 밖으로 나가는 target은 mask한다: price는 `t+k`, signal/change는 `t+barrier_horizon`이 조각 끝을 넘으면 제외(라벨은 전체 시계열에서 계산되므로 purge 구간·다음 split을 보지 않게 하기 위함). 라벨이 NaN인 위치도 제외. loss는 유효 위치의 (가중) 평균이고, window 내 봉 위치가 `min_context`(16)보다 작은 위치는 제외한다(마지막 위치는 항상 포함). `dense_weighting="linear"`면 뒤 위치일수록 가중치가 크다.
  - dense 모드의 train window는 마지막 봉이 가장 짧은 horizon target을 조각 안에 갖는 모든 window(`dense_window_ends`)라, last-position 샘플보다 `max(future_offset) − min(future_offset)`개 정도 많다(긴 horizon은 mask).
  - val 목표(early stopping)·평가·predict·신호 임계값·클래스 가중치는 모두 **마지막 위치만** 쓴다. 그래서 지표 의미는 이전과 같고, train loss(dense)와 val loss(마지막 위치)는 직접 비교하지 않는다.
- **patching**(`patch_len`, 기본 1=끔): `patch_len`봉을 Linear로 한 token으로 묶는다. 마지막 patch가 결정 봉에서 끝나도록 정렬하고, dense target은 각 patch의 끝 봉에 맞춘다. `window_size`의 약수여야 한다.
- **symbol embedding**(`use_symbol_embedding`): ticker key(`preprocessing.symbol_key`, 파일명 첫 `_` 앞, 대문자)를 train split에서 모은 vocab(`config.symbol_vocab`, checkpoint에 저장)으로 id화한다. id 0은 UNK(vocab에 없는 symbol, cross_symbol 모드의 val/test 등). 학습 중 `symbol_dropout`(0.1) 확률로 UNK로 바꿔 UNK embedding도 학습되게 한다.
- **달력 feature**(`use_time_features`): 봉 timestamp에서 공통 전처리(`preprocessing.calendar_features`)로 만든다. 세션 내 봉 순번(같은 날짜의 몇 번째 봉, 23에서 자름 — 시간대·서머타임에 영향 없음)과 요일은 learned embedding, 이전 봉과의 간격 `log1p(시간)`(야간·주말 gap)은 Linear. 모두 t와 t−1의 timestamp만 써서 미리 알 수 있는 값이다.
- checkpoint `format_version=3`은 vocab·구조 플래그(`symbol_vocab`, `model_flags`)를 담는다. format 2는 텐서 모양은 같아도 함수가 달라(양방향 attention, 대칭 conv) 명확한 오류로 거부한다. 다시 학습해야 한다.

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
| `data/fetch_alpaca.py` | Alpaca 시간봉 수집기(2016~현재, 아래 'Alpaca 시간봉 수집') |
| `data/exog.py` | exogenous 특징(시장 ETF, 전일 VIX, FOMC/CPI/실적일) 수집·생성 |
| `scripts/vol_exp.py`, `scripts/vol_report.py`, `scripts/run_vol_final.sh` | 변동성/레짐/방향 실험(walk-forward)과 집계 |
| `model/risk.py` | 리스크 레이어: `VolForecaster`(변동성 예측, save/load, walk-forward), `RiskOverlay`(예측 → 목표 노출), t+1 시가 체결 backtest, CLI(`backtest`/`fit`/`predict`) |
| `model/harnet.py` | HARNet 회귀기(OLS-HAR로 초기화한 선형층 + 0으로 초기화한 잔차망, QLIKE/MSE 손실, val 조기 종료). `risk.py`의 `harnet`/`harnet_x`/`ens2`가 사용 |
| `model/pooled.py` | 64종목 universe 목록, 공통 bar grid 정렬과 데이터 품질 표, 종목별 레짐/장벽 라벨(train 통계만 사용) |
| `scripts/pooled_exp.py`, `scripts/pooled_val.py` | HARNet·다종목 통합 walk-forward 실험(`run`/`report`/`quality`)과 val 정확도 집계 |
| `scripts/baselines.py` | 방향 신호용 비신경망 baseline |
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

학습 규칙(기본값은 `configs/default.toml`):
- 모델: dim 128 / ff 256 / 2층 / head 4 / dropout 0.2(attention 확률 dropout은 0). 약 0.28M 파라미터(symbol·달력 embedding 포함).
- AdamW lr 3e-4, weight decay 0.05(bias·norm 가중치는 0), 전체 예정 step의 5% 선형 warmup 후 step 단위 cosine으로 1e-5까지. grad clip 1.0. `lr_schedule="plateau"`면 val 목표 loss로 ReduceLROnPlateau.
- epoch마다 val에서 **학습 목표와 같은 loss**(가중 multitask loss, 정규화된 log-return 공간)만 계산한다. 이 값이 가장 낮은 epoch의 가중치를 보관하고, `early_stopping_patience`(15) epoch 동안 나아지지 않으면 멈춘다. 끝나면 best 가중치로 돌아가 전체 평가 리포트를 val·test 각 1회만 출력한다(test는 한 번만 평가). checkpoint도 best 가중치다.
- epoch마다 task별 loss(price/signal/change/total)를 train·val 각각 출력하고 TensorBoard `Loss/train_*`, `Loss/validation_*`에 기록한다. 가중치 `loss_weights`는 이 크기를 보고 조정한다.
- `num_seeds=N`이면 seed, seed+1, …로 N번, `walk_forward_folds=K`(chronological 전용)면 확장형 fold K개마다 학습한다. fold j는 시계열 앞쪽 `1 − (K−1−j)·test_ratio` 비율만 써서 같은 split 규칙을 적용한다(train이 늘고 val/test가 뒤로 이동). run이 2개 이상이면 checkpoint·TensorBoard 경로에 `_seed<s>_fold<f>`가 붙고, `metrics.jsonl`에 `record_type="aggregate"` 줄(val, test)로 지표별 `mean/std(표본)/n/values`가 추가된다.
- 속도: attention은 `F.scaled_dot_product_attention`, forward마다의 NaN/Inf 검사는 `debug_checks=true`일 때만, loss는 device tensor로 누적해 epoch당 한 번만 host로 옮긴다. `amp="auto"`는 CUDA(bf16 지원)에서만 bf16 autocast(CPU는 끔). 데이터는 작아서 `DeviceWindowLoader`가 feature/target을 device에 한 번 올리고 batch마다 index로 window를 gather한다(빈 daily tensor, padding, mask tensor 생성 없음: causal은 SDPA `is_causal`). dense target·mask도 symbol별로 한 번 계산해 행 index로 gather한다.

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

평가와 예측은 checkpoint에 저장된 scaler를 그대로 쓰고 다시 fit하지 않는다. checkpoint는 `format_version=3`(weights, config(symbol_vocab 포함), feature_cols, future_offset, Preprocessor, model_flags)이며, 이전 형식(format 2, `.pth`, raw state_dict, P1 dict)은 명확한 오류와 함께 거부한다. 다시 학습해야 한다. predict 결과의 `symbol_id`가 0이면 학습 vocab에 없는 symbol(UNK)이다.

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

## Alpaca 시간봉 수집 (`data/fetch_alpaca.py`)

yfinance 1h는 최근 730일만 주므로 2016년~현재 시간봉은 Alpaca Market Data로 받는다. `requests`로 REST(`/v2/stocks/bars`)를 직접 호출한다(alpaca-py보다 가볍고 429/페이지네이션을 직접 제어). 모듈 코드는 ChartModel_With_Server 저장소와 같고, 기본 출력 폴더와 지표 열 저장 여부만 다르다. 테스트는 모두 HTTP mock이다.

```sh
uv pip install --python .venv/Scripts/python.exe -r pyproject.toml --extra alpaca
python -m data.fetch_alpaca --symbols AAPL GOOGL TQQQ QQQ --start 2016-01-01 --end today --out data/alpaca
```

**키 발급**: alpaca.markets에 가입 → Paper Trading 계정 → API Keys 생성(무료, 입금 불필요). `.env.example`을 `.env`로 복사해 `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`를 채운다(`.env`는 git 제외, 다른 위치는 `--env-file PATH`). 환경변수가 `.env`보다 우선한다. 키는 출력/로그에 찍지 않는다.

- 봉 정의: 기본 `--timeframe 1h`는 30분봉을 받아 **09:30 ET 기준 정규장 1시간봉**으로 다시 묶는다(09:30-10:30 … 14:30-15:30, 15:30-16:00 반봉 → 하루 7봉; 13:00 조기 폐장일은 4봉, 마지막은 12:30-13:00). open=첫 값, high=최대, low=최소, close=마지막, volume=합. yfinance 1h 봉과 같은 구간이다. `--timeframe 1Hour`는 Alpaca 원본 정시 정렬 봉(09:00 봉 = 09:30-10:00 내용)이고 파일 태그가 `1hclock`이라 섞이지 않는다.
- 라벨: `Date`는 봉 시작 시각을 UTC로 바꿔 **시 단위로 내린** tz 없는 문자열이다(09:30 ET 봉 → 13:00 UTC(서머타임)/14:00 UTC). 기존 yfinance CSV와 같은 규칙이라 로더가 두 출처를 똑같이 다룬다.
- 출력: `{out}/{SYMBOL}_1h_alpaca_{start}_{end}.csv`(`--end`는 포함 날짜, `today` 가능), 열 `Date,open,high,low,close,volume`(로더가 지표/라벨을 다시 계산하므로 원시 OHLCV면 충분). `data/alpaca/`는 git 무시 대상이다.
- 옵션: `--feed sip|iex`(기본 `sip` = 전체 체결 통합 테이프. 무료 플랜도 15분 이전 SIP 과거 데이터 허용. `iex`는 2016년 데이터가 없고 거래량이 작다), `--adjustment all|split|dividend|raw`(기본 `all` = 분할+배당 보정), `--all-hours`(=`--include-extended`, `1Hour`에서만 프리/애프터 유지), `--no-resume`(=`--refresh`).
- 동작: 연 단위로 나눠 `next_page_token`으로 페이지를 이어 받고, 429/5xx는 지수 백오프(`Retry-After` 존중, 최대 6회). SIP 요청이 최근 15분 때문에 HTTP 403이면 끝 시각을 지금-16분으로 줄여 한 번 다시 요청한다. 이어받기: 같은 symbol/start 파일이 있으면 그 파일의 **마지막 거래일 전체를 버리고** 그날 00:00 ET부터 다시 받아 합친 뒤 파일명의 end를 갱신하고 이전 파일은 지운다(장중에 받아 덜 찬 날을 바로잡음).

주의
- **보정 기준이 시점마다 달라진다**: `adjustment=all`은 받은 시점 기준 보정이다. 이어받기 이후 새 분할/배당이 생기면 과거 구간과 기준이 어긋나므로 **분할·배당 뒤에는 `--no-resume`으로 전체를 다시 받는다**(TQQQ처럼 분할이 잦은 종목 특히).
- yfinance 1h CSV는 배당 보정이 없고 받은 시점의 분할 기준이라, `all` 파일과는 배당 몫(AAPL 약 0.44%)이나 이후 분할 배수(TQQQ 2025-11 2:1 → 2배)만큼 가격이 다르다. `--adjustment split`으로 같은 기간을 받아 비교하면 봉 내용이 거의 같다(close 차이 중앙값 0%).
- 조기 폐장일의 12:30-13:00 반봉은 Alpaca 파일에만 있다(기존 yfinance CSV에는 빠져 있음). 조기 폐장 규칙(7/3·12/24 월~목, 추수감사절 다음 날)은 모듈 안에 있고, 그 밖의 임시 단축 거래는 반영하지 않는다.

## 변동성·레짐 실험과 exogenous 특징

```sh
python -m data.exog fetch --env-file PATH/.env      # ETF 1h(Alpaca) + ^VIX/^VIX9D/^VIX3M·실적일(yfinance) -> data/exog/ (git 무시)
python scripts/vol_exp.py --task vol --feats exog --models baselines harx hgb tf --seeds 0 1 2
python scripts/vol_report.py --strategy             # runs/vol/results.jsonl 집계
```

- 타깃: 미래 실현변동성 log√Σr²(h=1,7,14,30), 종목별 train 3분위 레짐, 방향 무관 barrier 도달, 방향.
- baseline: persistence, EWMA, HAR-RV(+시간대, +VIX/이벤트), GARCH(1,1)(`arch`), HGB. 모델: 작은 Transformer(최근 64봉).
- 인과성: ETF는 같은 봉(봉 종가 시점에 알려짐), 일별 VIX는 **하루 지연**(D일 봉은 D-1 종가), FOMC·CPI는 미리 공지된 날짜(코드에 목록과 출처), 실적일은 yfinance(장 마감 후 발표는 다음 거래일, 남은 일수는 15거래일로 상한). `tests/test_vol_exog.py`가 미래 값을 바꿔도 과거 특징이 그대로인지 확인한다.
- 결과는 `runs/experiments_sample.md`에 있다. 요약: 변동성은 HGB+exog가 HAR보다 h=7/30에서 MSE 13-16%, QLIKE 16-18% 좋다(3/3 fold). 변동성 타깃 포지션은 B&H 대비 Sharpe가 같고 MDD가 약 3%p 낮다. 방향은 exog를 넣어도 edge가 없다.
- 필요 패키지(GPU venv에 설치함): `arch`, `yfinance`, `scipy`.

## 리스크 관리 레이어 (`model/risk.py`)

변동성 예측으로 **종목별 목표 노출(0~cap)** 을 계산한다. 주문은 내지 않는다(연구용 출력이며 투자 조언이 아니다).

- `VolForecaster`: 미래 log 실현변동성 log√Σr²(h=7봉=1거래일, h=30봉)을 예측한다. 방법은 `ewma`(hl 35봉), `har`(log-HAR+시간대), `harx`(log-HAR + HGB와 **같은** exog 열, OLS), `harx_lvl`(분산 수준 HAR-X), `hgb`(base+exog HGB), `ens`(hgb와 harx의 log-RV 단순 평균)이다. `fit(frames, train_end)`는 타깃 구간이 `train_end` 앞에서 끝나는 표본만 쓴다. train에서만 계산한 통계(종목별 결정 봉 예측의 중앙값·3분위, 분산 보정 계수, 선형모형 결측 대체값)와 설정·특징 목록을 `save/load`(pickle + 사람이 읽는 `.json`)로 저장한다. `walk_forward()`는 fold마다 train만으로 다시 학습한다.
- `RiskOverlay` + `OverlayConfig`: 정책은 `vt`(목표변동성 = k × train 중앙값 예측변동성, 노출 = k·exp(median−p)), `regime`(train 예측 3분위 기준 high/mid 구간에서 노출 축소), `combo`(vt × regime), `bh`이다. 공통 규칙은 EMA 평활(`smooth`), no-trade band(`band`), 최소 노출(`floor`), 상한(`cap`, 1.5는 레버리지), drawdown brake(전략 낙폭이 X를 넘으면 노출 × `dd_mult`, X·`dd_release` 아래로 회복하면 해제)이다.
- 체결 시점은 고정이다. 하루 마지막 1h 봉 종가에서 결정하고 **다음 거래일 시가에 체결**한다. 밤사이 갭(종가→시가)은 이전 노출로, 시가→종가는 새 노출로 받고, 비용은 시가에서 |Δ노출| × bp로 낸다. 현금 수익률과 레버리지 차입 비용은 0으로 둔다.

```sh
python -m model.risk backtest                      # 3-fold walk-forward 비교 -> runs/risk/ (report.md, records.jsonl, sharpe_tests.json, ...) 약 2.5분, CPU
python -m model.risk fit                           # 전체 이력으로 배포용 학습 -> checkpoints/risk/ (forecaster.pkl/.json, policy.json)
python -m model.risk fit --method hgb --out checkpoints/risk_hgb
python -m model.risk predict [--symbols TQQQ]      # 최신 봉 기준 예측 변동성 + 다음 시가 권장 노출(JSON)
python model/predict.py --checkpoint ... --data ... --risk-model checkpoints/risk --risk-symbol AAPL   # 기존 예측 출력에 "risk" 항목 추가
```

`predict`는 정책의 경로 의존 상태(평활, band, drawdown)를 최근 252거래일 재생으로 만든다. exog 캐시가 가격 데이터보다 오래되면 `warning`을 붙인다(`python -m data.exog fetch`로 갱신).

### 실험 설정
- 데이터: AAPL/GOOGL/QQQ/TQQQ 1h(2016-01~2026-11-27). expanding walk-forward 3 fold(70/15/15, 경계는 거래일 시작에 맞춤). test 구간: fold0 2022-06-27~2023-08-17, fold1 2023-11-15~2025-04-09, fold2 2025-04-10~2026-11-27.
- 선택: fold마다 정책 grid(vt: h∈{7,30}·k∈{0.6..1.5}·band∈{0,0.1,0.2}·smooth∈{1,0.5}·floor∈{0,0.25}, vt15는 cap 1.5, regime: high∈{0,0.25,0.5}·mid∈{1,0.75}, combo: k·high·dd∈{없음,10,20,30%})에서 **val의 4종목 평균 Sharpe(5bp)** 가 가장 높은 설정을 고른다. 예측기마다 같은 grid와 같은 규칙을 쓰므로 차이는 예측에서 온다. test는 보고만 한다.
- 지표: 일별 수익률 기준 CAGR, 연변동성, Sharpe, Sortino, MDD, Calmar, 연 회전율(one-way), 평균 노출, 비용 drag(0bp 대비 CAGR 감소). PORT = 4종목 sleeve 동일가중(매일 재조정, sleeve 간 비용 무시). "같은 변동성 B&H MDD"는 B&H 수익률을 전략의 실현변동성에 맞게 상수배한 뒤의 MDD로, 노출을 줄여서 생긴 효과와 타이밍 효과를 나눠 보려는 것이다.
- 통계: 세 test 구간(겹치지 않음, 약 1,100거래일)을 이어 붙여 짝지은 stationary bootstrap(평균 block 10일, 4,000회)으로 ΔSharpe의 95% CI와 양측 p를 구한다.

### 예측 정확도 (test, 종목 통합, mean±std over fold)
| 예측 | h=7 MSE | h=7 QLIKE | h=30 MSE | h=30 QLIKE |
|---|---|---|---|---|
| EWMA | 0.360±0.061 | 0.631±0.101 | 0.153±0.036 | 0.316±0.074 |
| log-HAR+시간대 | 0.290±0.042 | 0.612±0.091 | 0.136±0.026 | 0.287±0.069 |
| log-HAR-X(같은 exog) | 0.258±0.026 | 0.544±0.070 | 0.117±0.021 | **0.251±0.063** |
| HAR-X(분산 수준) | 1.028±0.192 | 2.329±0.270 | 0.673±0.119 | 1.686±0.504 |
| HGB+exog | 0.251±0.022 | 0.585±0.044 | 0.115±0.026 | 0.288±0.081 |
| **앙상블 HGB+log-HAR-X** | **0.244±0.025** | **0.535±0.057** | **0.108±0.023** | **0.251±0.065** |

QLIKE는 train 분산 보정 계수를 쓴다. HGB는 train에 과적합한 만큼 보정 계수가 작게 잡혀 QLIKE가 불리하다(이전 실험은 val 보정이라 0.515였다). 같은 exog를 넣은 log-HAR-X가 HGB와 MSE가 거의 같다(h7 0.258 vs 0.251, h30 0.117 vs 0.115). 즉 ML 이득의 대부분은 exog 특징에서 온다. 앙상블이 가장 좋지만 차이는 작다. 수준 HAR-X는 log 공간에서 매우 나쁘다.

### 오버레이 결과 (test, 5bp, mean±std over 3 fold; fold마다 val로 선택한 정책)
| 종목 | 예측 | 정책 | Sharpe | ΔSharpe vs EWMA [95% CI] p | CAGR % | MDD % | 같은 변동성 B&H MDD % | 노출 | 연 회전 | drag 5/10bp |
|---|---|---|---|---|---|---|---|---|---|---|
| PORT | B&H | - | 0.92±0.40 | - | 27.9±13.8 | 31.8±4.9 | 31.8 | 1.00 | 0 | 0.05/0.09pp |
| PORT | EWMA | vt | 0.99±0.34 | - | 16.6±8.7 | 15.8±1.5 | 16.2±1.6 | 0.55 | 1.3 | 0.09/0.19pp |
| PORT | HAR | vt | 0.99±0.32 | -0.04 [-0.21, +0.13] 0.60 | 15.2±5.4 | 15.0±2.4 | 15.9±2.5 | 0.52 | 2.2 | 0.14/0.27pp |
| PORT | HAR-X | vt | 0.97±0.36 | +0.01 [-0.19, +0.21] 0.92 | 19.2±11.9 | 18.3±2.3 | 18.1±1.5 | 0.63 | 5.5 | 0.37/0.73pp |
| PORT | HGB | vt | 0.93±0.37 | -0.04 [-0.22, +0.15] 0.66 | 18.1±11.1 | 18.5±2.8 | 18.0±1.6 | 0.63 | 8.4 | 0.56/1.12pp |
| PORT | 앙상블 | vt | 0.99±0.35 | +0.01 [-0.19, +0.20] 0.95 | 20.3±10.9 | 20.2±2.4 | 19.6±0.3 | 0.68 | 3.6 | 0.24/0.48pp |
| PORT | HGB | vt cap1.5 | 0.94±0.30 | -0.12 [-0.46, +0.23] 0.51 | 16.0±3.2 | 19.1±6.3 | 19.6±7.1 | 0.67 | 3.1 | 0.21/0.41pp |
| PORT | HGB | regime | 0.73±0.52 | -0.07 [-0.46, +0.30] 0.72 | 16.2±13.5 | 19.9±3.6 | 19.7±5.7 | 0.67 | 23.0 | 1.32/2.62pp |
| PORT | HGB | combo(+DD) | 0.87±0.39 | -0.01 [-0.35, +0.33] 0.96 | 15.5±8.9 | 17.7±1.8 | 18.2±3.5 | 0.66 | 15.2 | 0.81/1.73pp |
| TQQQ | B&H | - | 0.75±0.19 | - | 32.4±16.0 | 56.4±2.5 | 56.4 | 1.00 | 0 | 0.05/0.10pp |
| TQQQ | EWMA | vt | 0.84±0.09 | - | 24.4±4.7 | 29.1±6.2 | 30.6±5.1 | 0.54 | 1.1 | 0.08/0.16pp |
| TQQQ | HAR | vt | 0.91±0.25 | +0.05 [-0.16, +0.26] 0.62 | 26.0±8.1 | 26.7±6.5 | 29.9±4.0 | 0.51 | 1.9 | 0.13/0.26pp |
| TQQQ | HAR-X | vt | 0.79±0.16 | -0.01 [-0.25, +0.23] 0.94 | 26.7±11.9 | 34.3±7.8 | 34.6±5.7 | 0.63 | 5.6 | 0.40/0.79pp |
| TQQQ | HGB | vt | 0.73±0.22 | -0.08 [-0.32, +0.18] 0.52 | 23.4±11.8 | 35.9±10.4 | 34.1±6.5 | 0.63 | 7.7 | 0.53/1.06pp |
| TQQQ | 앙상블 | vt | 0.81±0.18 | +0.01 [-0.22, +0.23] 0.91 | 28.5±11.5 | 37.7±7.0 | 37.2±4.1 | 0.69 | 3.6 | 0.26/0.51pp |
| TQQQ | HAR-X | combo(+DD) | 0.92±0.08 | +0.23 [-0.19, +0.65] 0.28 | 27.7±3.9 | 26.6±4.5 | 30.5±3.6 | 0.56 | 16.9 | 1.20/3.24pp |
| AAPL | B&H / EWMA / HGB | vt | 0.93 / 0.80 / 1.00 | HGB +0.18 [-0.11, +0.45] 0.23 | 24.3 / 13.9 / 17.8 | 25.1 / 16.1 / 15.7 | - / 14.5 / 14.7 | 1 / 0.62 / 0.67 | | |
| GOOGL | B&H / EWMA / HGB | vt | 0.73 / 0.79 / 0.70 | HGB -0.08 [-0.29, +0.14] 0.46 | 20.9 / 14.1 / 14.9 | 31.8 / 16.3 / 19.9 | - / 16.7 / 19.7 | 1 / 0.49 / 0.59 | | |
| QQQ | B&H / EWMA / HGB | vt | 0.92 / 0.99 / 0.89 | HGB -0.07 [-0.29, +0.15] 0.54 | 19.8 / 10.7 / 11.2 | 21.3 / 10.5 / 12.7 | - / 10.9 / 12.4 | 1 / 0.54 / 0.64 | | |

전체 표(종목 × 예측 6종 × 정책 5종, Sortino·Calmar 포함)는 `runs/risk_results.md`와 `runs/risk/report.md`에 있다.

해석:
- **더 좋은 예측이 오버레이 성과를 의미 있게 높이지 않았다.** HGB/앙상블은 예측 오차가 EWMA보다 30% 작고 HAR보다 13-20% 작지만, 정책 5종 × 종목 5개에서 ΔSharpe(vs EWMA, HAR, HAR-X) 95% CI가 거의 모두 0을 포함한다. 275개 비교 중 p<0.05는 4개이고, 모두 앙상블이 **더 나쁜** 쪽이다(다중 비교를 감안하면 우연 수준). HGB 노출은 하루 단위로 더 많이 움직여(연 회전 8 vs EWMA 1.3) 비용 drag도 커진다.
- 변동성 타깃 자체의 효과는 위험 축소다. MDD가 B&H의 절반 수준이고(PORT 31.8→15-20%, TQQQ 56→27-38%) Sharpe는 B&H와 통계적으로 같다(PORT EWMA vt +0.12 [-0.20, +0.43]). 하지만 "같은 변동성 B&H MDD"가 전략 MDD와 거의 같으므로, MDD 감소는 대부분 **평균 노출을 줄인 결과**이고 타이밍 효과는 작다(TQQQ HAR vt 26.7% vs 29.9%가 가장 큰 차이다).
- regime 필터와 drawdown brake(combo)는 회전이 커서(대부분 연 13-33) 비용을 빼면 vt보다 낫지 않다. cap 1.5(레버리지)는 이득이 없었다(HAR은 val에서 cap 1과 같은 설정을 골랐고, 나머지는 Sharpe가 같거나 낮았다).
- val로만 고른 고정 기본값(아래)은 모든 fold의 val 평균으로 정했다. val 구간이 모두 2025-04-09 이전이므로 fold2 test에서만 깨끗하게 평가된다: PORT Sharpe 1.38(B&H 1.48), MDD 13.3%(B&H 24.8%), 노출 0.57, 회전 1.5. TQQQ Sharpe 0.98(B&H 1.01), MDD 29.7%(B&H 52.8%).

권장 기본 정책(`DEFAULT_POLICY`, `fit` 기본값): **vt, cap 1.0, h=30, k=0.6(목표변동성 = 0.6 × train 중앙값 예측변동성), band 0.2, smooth 0.5, floor 0, DD brake 없음, 예측기 HAR.** HGB도 val에서 floor(0.25)만 다른 같은 설정을 골랐다. 예측기는 HAR을 기본으로 한다. 성과가 같으면 더 단순하고 회전이 낮은 쪽이 낫기 때문이다. 변동성 숫자 자체(리스크 보고)는 앙상블/HGB가 더 정확하다. cap이 걸리지 않는 구간에서는 Sharpe가 k와 무관하므로, k는 성과 변수라기보다 **위험 예산**(원하는 변동성)으로 정하면 된다. 0.6은 grid의 하한이다.

### 제약
- 투자 조언이 아니다. 비용은 회전당 5/10bp 고정이다. 슬리피지, 시가 체결 불확실성, 차입 비용(cap 1.5), 현금 이자, 세금은 넣지 않았다. 레버리지 ETF(TQQQ)의 실제 체결·괴리도 반영하지 않았다.
- test는 3개 구간, 약 4.4년이다. bootstrap CI가 넓어서 ΔSharpe 0.2 정도의 차이는 검출하기 어렵다.
- 정책 grid 선택 기준은 val Sharpe 하나다. MDD나 Calmar 기준으로 고르면 결과가 다를 수 있다(시험하지 않음).
- 결정은 하루 1번(마지막 봉)이다. `periods(mode='bar')`로 봉 단위도 계산할 수 있지만 실험하지 않았다.
- HGB 하이퍼파라미터는 고정이다(이전 실험과 같고 튜닝하지 않음). Transformer 예측기는 이 레이어에 넣지 않았다(이전 실험에서 HGB+exog보다 나빴다).

### 추가 옵션: HARNet, 다종목 통합 학습, 종목별 라벨링 (모두 opt-in)

기존 기본값(`METHODS`, CLI 기본 예측기·정책, `DEFAULT_POLICY`, `DEFAULT_METHOD='har'`, 저장 형식)은 그대로다. 기존 출력은 변경 전 master에서 만든 스냅샷과 같다(`tests/test_additivity.py`, `tests/data/`). 예전 checkpoint도 그대로 로드된다.

- `VolForecaster` 새 방법: `harnet`(HAR 설계), `harnet_x`(HAR-X와 같은 exog 열), `ens2`(구성원 평균, 기본 `harnet_x`+`harx`, `ens_members=[...]`로 변경). HARNet은 OLS로 맞춘 log-HAR(-X)를 선형층 초기값으로 쓰고, 잔차 MLP(또는 `arch='tcn'`: 최근 log|r|에 대한 dilated causal conv)의 출력층을 0으로 초기화한다. 그래서 step 0의 예측은 HAR(-X)와 같다. scaling은 train 행에서만 계산한다. 조기 종료는 walk-forward의 val 구간으로 한다(`fit(..., val_end=)`; val이 없으면 종목마다 train의 마지막 15%). GPU가 있으면 GPU를 쓴다. 기본값은 val로 골랐다(MSE 손실, lr 3e-4, dropout 0.3, wd 1e-2). `harnet_params={'loss': 'qlike', ...}`로 바꿀 수 있다.
- 종목별 정규화: `target_norm='symbol'`(log-RV를 종목별 train 평균·표준편차로 z-score; `'global'`은 통합 통계), `feat_norm='symbol'`(연속 특징을 종목별 train 통계로 표준화). `commonality=True`는 공통 bar grid에서 64종목 횡단면 평균 log-RV(1/7/35/147봉), 횡단면 표준편차, SPY log-RV를 추가한다. 모두 봉 t의 종가까지만 쓴다.
- 종목별 라벨(`model/pooled.py`): 레짐 3분위(`regime_thresholds`)와 변동성 장벽 k·σ_종목·√h(`barrier_sigma` + `barrier_labels`, `labels.triple_barrier_labels` 사용)를 그 종목의 train 구간 통계로 정한다. `mode='global'`은 비교용이다.
- `python -m model.risk backtest --forecasters ... harnet_x ens2`도 쓸 수 있다(기본 목록은 그대로).

```sh
python -m data.fetch_alpaca --symbols <pooled.UNIVERSE> --start 2016-01-01 --end 2026-11-27 --out data/alpaca --env-file <.env>
python scripts/pooled_exp.py quality                       # 데이터 품질 -> runs/pooled/quality.csv
python scripts/pooled_exp.py run --set universe --methods harx hgb harnet_x --commonality --tag uni_cm
python scripts/pooled_exp.py report --spec runs/pooled/spec_part1.txt --ref "HAR-X P4" --labels "HAR-X PU cm"
```

데이터: universe는 원래 4종목에 대형주 51개와 ETF 9개를 더한 64종목이다(Alpaca SIP, adjustment=all, 09:30 기준 1h, 2016-01-04~2026-11-27, 종목당 19,114-19,128봉, git 무시 `data/alpaca/`).
- tech: MSFT AMZN NVDA META AVGO ORCL ADBE CRM CSCO INTC AMD QCOM TXN
- comm: NFLX DIS CMCSA VZ T
- fin: JPM BAC WFC GS MS C V MA AXP
- health: JNJ UNH PFE MRK ABBV LLY TMO ABT
- staples: WMT PG KO PEP COST
- discretionary: HD MCD NKE SBUX
- energy/industrial: XOM CVX CAT BA HON UNP LMT
- ETF: SPY IWM XLK XLF XLE XLV XLY TLT GLD

모든 종목이 2016-01-04부터 있어서 상장이 늦어 제외한 종목은 없다. META(구 FB)는 Alpaca가 전체 이력을 META로 준다. BRK.B 같은 점 표기 티커는 일부러 뺐다. 중복 봉과 NaN은 없다. NYSE 상장 종목은 2021-10-25와 2022-03-08에 SIP 봉이 6-7개씩 빠져 있다(종목당 최대 14봉). 이 봉은 직전 종가의 평평한 봉으로 채웠다(수익률 0). 상장이 늦거나 결측이 많은 종목을 자동으로 빼는 규칙은 `align_universe`에 있다. 다른 종목의 exog 실적일 특징은 AAPL/GOOGL 실적일을 대리값으로 쓴다(기존 QQQ/TQQQ와 같은 규칙, 종목별 실적일은 받지 않음).

결과(test, 3 fold; 전체 표는 `runs/risk_results.md`):
- **HARNet**: test에서 HAR(-X)와 사실상 같다. harnet_x vs HAR-X: h7 MSE -0.7%(p 0.04), QLIKE -0.4%(p 0.38). h30은 +1.2/+2.4%(유의하지 않음). ens2도 HAR-X와 같다. 기존 `ens`(HGB+HAR-X)가 여전히 가장 정확하다. 기본 정책 오버레이의 ΔSharpe는 모두 CI가 0을 포함한다.
- **원래 4종목**: 64종목 통합과 공통 특징 모두 같은 특징의 HAR-X를 fold 잡음 이상으로 이기지 못했다. 가장 좋은 HGB PU cm도 MSE는 -1.5/-3.8%(CI가 0 포함)이고 h7 QLIKE는 +4%로 더 나쁘다.
- **64종목 전체**: 통합 학습이 종목별 학습보다 확실히 낫다(HAR-X MSE 4-9%, HGB 16-32% 낮음). 통합 HGB가 가장 좋다(HAR-X 대비 h7 -4.9%, h30 -10.3%, p<0.001). 공통 특징은 HAR-X에서만 작게 도움이 됐다(-1.4~-2.2%).
- **종목별 정규화**: 선형 모델에서는 ±1% 이내로 거의 무관하다. HGB에서는 해롭다(64종목 h30 MSE +8~+14%).
- **종목별 라벨**: 종목 간 클래스 비율을 맞춘다. 예를 들어 4종목 장벽 hit 비율 범위가 통합 기준 [0.02, 0.53]에서 종목별 기준 [0.11, 0.25]로 좁아진다. 통합 라벨의 높은 F1/AUC는 대부분 종목 간 변동성 수준 차이를 맞힌 결과다.
- **오버레이**: Sharpe가 체계적으로 바뀌지 않았다. 약 60개 비교 중 p<0.05는 4개로, 다중 비교를 감안하면 우연 수준이다. 그래서 배포 기본값(HAR, `DEFAULT_POLICY`)은 바꾸지 않았다.

실행 시간(RTX 4070 laptop + CPU 32 thread): HARNet 4종목 fold당 약 5-15초, 64종목 통합 fold당 약 70-80초. HGB 64종목 통합 fold당 약 75-100초. 전체 실험은 약 1시간 걸렸다. Transformer vol head는 이번에 다시 돌리지 않았다(이전 실험에서 HGB보다 나빴다).

## 알려진 제약 / 아직 검증하지 않은 것

- 기본 라벨(변동성 장벽 k=1.0)의 실제 CSV 클래스 분포(sell/hold/buy, %): AAPL 21.6/56.1/22.3, GOOGL 21.4/53.5/25.1, TQQQ 22.3/52.9/24.8, QQQ(2023-08-03~) 22.4/52.0/25.6. 고정 5%/7%에서는 AAPL hold 94.6%, GOOGL 93.0%, TQQQ 65.8%였다. 라벨 계산만 했고 학습은 하지 않았다.
- 신호 임계값은 val 하나에서 고르므로 val이 짧으면 과적합될 수 있다. 다중 seed·walk-forward 결과의 표준편차로 확인해야 한다.
- AMP(bf16)와 GPU 경로는 테스트하지 않았다(테스트는 CPU 전용).

- 실데이터 실험 결과는 `runs/experiments_sample.md`(방향 신호는 edge 없음, 변동성 예측은 HAR보다 나음)와 `runs/risk_results.md`(리스크 레이어: 더 좋은 예측이 오버레이 Sharpe를 높이지 않음)에 있다. 테스트는 합성 데이터의 동작만 확인한다.
- 예전 checkpoint(`.pth`, format 2)는 호환되지 않는다(RoPE 수정, layer별 가중치, 입출력 형식, causal 구조 변경). 재학습 필요.
- dense loss·patching·symbol/달력 embedding이 실제 성능에 주는 효과는 미검증이다(합성 데이터의 동작만 확인). 하루 봉 수가 24를 넘는 데이터(예: 15분봉)는 세션 순번이 23에서 잘린다.
- `daily_paths`는 무시한다(모델은 hourly window만 사용).
- `reinit_percent`는 예약 필드로 아직 쓰이지 않는다. `val_clip_range`는 기본 0(끔).
- Transformer 파이프라인은 symbol 공통 scaler를 쓰고, symbol별 scaler와 비교하지 않았다(리스크 레이어의 비교는 "추가 옵션" 절).
- `data/`의 `TQQQ_... copy.csv`는 중복 파일이다(건드리지 않음).
- GPU 경로와 장시간 학습은 테스트하지 않았다(테스트는 CPU 전용).
