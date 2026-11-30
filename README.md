# Sample_Chart_Model

미국 주식·ETF의 1시간봉(1h)으로 (1) 가격·방향·triple-barrier 신호를 내는 causal Transformer와 (2) 변동성 예측 기반 리스크 레이어(목표 노출 계산)를 실험하는 연구용 저장소다. 실데이터 실험의 결론은 정직하게 말해 **방향 예측 edge는 없고, 변동성 예측은 HAR 기준선보다 낫다**는 것이다. 주문을 내는 코드는 없으며 투자 조언이 아니다.

## 결과 요약 (상세는 [docs/experiments.md](docs/experiments.md))

- **방향/신호**: Transformer(여러 설정)·HGB·logreg 모두 test macro-F1 약 0.36-0.40으로 다수 클래스보다 조금 나을 뿐이고 B&H를 이기지 못했다. exogenous 특징(시장 ETF, VIX, 이벤트)을 넣어도 방향 edge는 없다. 신호 backtest는 이제 t+1 시가 체결이 기본이며 예전 신호 봉 종가 체결보다 Sharpe가 낮다(HGB 신호 0.63 → 0.54, B&H 0.78).
- **변동성 예측**: HGB+exog와 log-HAR-X가 HAR보다 h=7/30에서 MSE 13-16%, QLIKE 16-18% 좋다(3/3 fold). 4종목 기준 이득의 대부분은 모델이 아니라 exog 특징에서 온다. 64종목 통합 학습(pooled)은 HAR-X보다 HGB가 h=7 -4.9%, h=30 -10.3%(p<0.001)로 더 좋다. **종목별 실적일**을 쓰면 64종목 HGB가 AAPL/GOOGL 대리값 대비 MSE -5.7/-11.4%, QLIKE -17/-19% 더 좋아진다(모든 fold). 일 단위(1/5/20거래일) 타깃에서도 64종목 통합 HGB가 daily HAR보다 MSE 9-13% 낮다.
- **리스크 오버레이**: 변동성 타깃 노출은 평균 노출을 줄여 MDD를 B&H의 절반 수준으로 낮추지만 Sharpe는 B&H와 통계적으로 같다. 더 좋은 변동성 예측이 오버레이 Sharpe를 의미 있게 올리지 못했다(ΔSharpe 95% CI가 거의 모두 0 포함). val Calmar/MDD로 정책을 골라도, 봉 단위로 리밸런싱해도 나아지지 않았다. 현금 수익 3%를 넣으면 기본 정책 CAGR이 +1.7%p 오르지만 초과수익 기준 Sharpe의 B&H 대비 차이는 그대로다.
- **배포 기본값**: 리스크 레이어의 기본 예측기는 HAR(`DEFAULT_METHOD='har'`)로 유지한다. 64종목 통합 HGB는 예측은 더 정확하지만 오버레이 Sharpe 이득이 유의하지 않아 opt-in 옵션(`scripts/pooled_exp.py`, `VolForecaster('hgb', symbols=<universe>)`)으로만 둔다.
- 전체 표: [`runs/experiments_sample.md`](runs/experiments_sample.md)(신호·변동성·exog), [`runs/risk_results.md`](runs/risk_results.md)(리스크 오버레이·HARNet·64종목), [`runs/pooled/report_part1.md`](runs/pooled/report_part1.md)(통합 학습 원표), [`runs/risk_v/summary.md`](runs/risk_v/summary.md)(오버레이 변형), [`runs/signal_bt/report.md`](runs/signal_bt/report.md)(신호 backtest), [`runs/daily_vol/report.md`](runs/daily_vol/report.md)(일 단위 변동성), [`runs/pooled/report_earn.md`](runs/pooled/report_earn.md)(종목별 실적일). 원자료(jsonl/npz/로그)는 git에 없고 각 문서의 명령으로 다시 만든다.

## 빠른 시작

Python ≥ 3.13, [uv](https://docs.astral.sh/uv/). 의존성은 `pyproject.toml` 한 곳에서만 관리한다(`requirements.txt` 없음).

```sh
# CPU venv (테스트용)
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r pyproject.toml --extra dev --extra alpaca
# 변동성·exog 실험에는 추가로: arch yfinance scipy  (notebook은 --extra notebook)

# GPU venv (학습/실험용): CUDA index는 드라이버에 맞는 것을 고른다(예: cu128)
uv venv --python 3.13 .venv-gpu
uv pip install --python .venv-gpu/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-gpu/Scripts/python.exe -r pyproject.toml --extra dev --extra alpaca
uv pip install --python .venv-gpu/Scripts/python.exe arch yfinance scipy
```

Linux/macOS는 `.venv/bin/python`을 쓴다. Alpaca 키는 `.env.example`을 `.env`로 복사해 채운다(`.env`는 git 제외, 값은 절대 커밋하지 않는다).

```
ALPACA_API_KEY=
ALPACA_SECRET_KEY=
```

코드는 설치되는 패키지가 아니라 저장소 루트 기준 모듈(`model/`, `data/`)이다. 스크립트는 `python model/train.py ...`, 모듈은 `python -m model.risk ...`로 **저장소 루트에서** 실행한다.

## 데이터

- **출처**: Alpaca Market Data, `feed=sip`, `adjustment=all`(분할+배당 보정), **09:30 ET 기준 정규장 1시간봉**(하루 7봉, 조기 폐장일 4봉). 2016-01 ~ 현재.
- **위치**: `data/alpaca/{SYMBOL}_1h_alpaca_{start}_{end}.csv`(git 제외). 열은 `Date,open,high,low,close,volume`. exogenous 원자료와 실적일 캐시는 `data/exog/`(git 제외). `data/*.csv`(AAPL/GOOGL/TQQQ/QQQ 2023-08~2025-08, QQQ 일봉)는 yfinance로 받은 작은 예제 파일이다(코드·테스트는 읽지 않는다).
- **섞지 않는다**: yfinance 1h CSV와 Alpaca CSV는 배당 보정·분할 기준·조기 폐장 반봉이 달라 가격이 다르다. 한 실험에서는 한 출처만 쓴다.
- **분할·배당 뒤에는 `--refresh`로 전체를 다시 받는다**(이어받기는 과거 구간과 보정 기준이 어긋난다).

```sh
python -m data.fetch_alpaca --symbols AAPL GOOGL TQQQ QQQ --start 2016-01-01 --end today --out data/alpaca
python -m data.fetch_alpaca --symbols TQQQ --start 2016-01-01 --end today --out data/alpaca --refresh
python -m data.exog fetch            # ETF 1h(Alpaca) + VIX·AAPL/GOOGL 실적일(yfinance) -> data/exog/
python -m data.exog earnings         # 64종목 실적일(yfinance, 캐시; --refresh로 다시 받음) -> data/exog/earnings_<SYM>.csv
```

자세한 봉 정의·라벨 규칙·64종목 universe·exog 인과성은 [docs/data.md](docs/data.md).

## 프로젝트 구조

| 경로 | 역할 |
|---|---|
| `model/model.py` | `ModelConfig`(모든 설정 기본값), `load_config`, `TransformerModel`, `FocalLoss` |
| `model/preprocessing.py` | CSV 읽기, 지표 재계산·stationary feature, train에서만 fit하는 `Preprocessor` |
| `model/labels.py` | triple-barrier 라벨 |
| `model/train.py` / `evaluate.py` / `predict.py` | 학습 CLI / split·baseline·지표·backtest·checkpoint·평가 CLI / 마지막 window 예측 |
| `model/risk.py` | 리스크 레이어: `VolForecaster`, `RiskOverlay`, t+1 시가 backtest, CLI(`backtest`/`fit`/`predict`) |
| `model/harnet.py` | HARNet 회귀기(opt-in, `risk.py`의 `harnet`/`harnet_x`/`ens2`가 사용) |
| `model/pooled.py` | 64종목 universe, 공통 bar grid 정렬·품질 표, 종목별 레짐/장벽 라벨 |
| `model/window_gather.py` | 다종목 window를 GPU에서 배치마다 gather(`WindowGather`, 미리 만들지 않음; `vol_exp.py --loader gather`, `pooled_exp.py --methods tf`) |
| `data/fetch_alpaca.py`, `data/exog.py` | Alpaca 1h 수집기, exogenous 특징 |
| `scripts/` | `vol_exp.py`·`vol_report.py`(변동성/방향 실험), `pooled_exp.py`·`pooled_val.py`(통합 실험), `gen_report.py`(TF 일반화 비교 표), `daily_vol.py`(일 단위 변동성), `signal_bt.py`(신호 backtest 변형), `risk_variants_report.py`(오버레이 변형 요약), `baselines.py`, `run_exps.sh`·`batch1.sh`·`run_vol_final.sh`(실험 실행 묶음), `test.ps1`·`test.sh` |
| `configs/default.toml` | 모든 설정 필드의 기본값과 설명(테스트가 코드 기본값과 일치 검사) |
| `tests/` | pytest(합성 데이터, CPU) |
| `parse_chart.ipynb` | yfinance CSV 생성·라벨 탐색(선택, `--extra notebook`) |
| `runs/` | 실험 결과 문서(추적: `experiments_sample.md`, `risk_results.md`, `pooled/`의 보고서·spec·품질 표). 로그·jsonl·`runs/risk/`·`runs/vol/` 원자료는 git 제외 |

데이터 흐름과 모델 구조 설명은 [docs/architecture.md](docs/architecture.md).

## 학습·평가·예측

설정 우선순위: `ModelConfig` 기본값 < `--config` 파일(.toml/.json) < `--set key=value` < `--epoch/--device/--seed/--checkpoint-path`. 알 수 없는 키는 오류다.

```sh
python model/train.py --data data/alpaca/AAPL_1h_alpaca_2016-01-01_<end>.csv data/alpaca/GOOGL_1h_alpaca_2016-01-01_<end>.csv \
    --config configs/default.toml --set epoch=50 --device cuda
python model/evaluate.py --checkpoint checkpoints/seed_<seed>_window_<W>.pt --data <csv> --split test
python model/predict.py  --checkpoint checkpoints/seed_<seed>_window_<W>.pt --data <csv>
```

- 산출물(모두 git 제외): `checkpoints/seed_<seed>_window_<W>.pt`, `logs/`(TensorBoard), `runs/metrics.jsonl`(한 줄 = 한 번의 평가), `runs/performance.txt`, `preprocessed_data/preprocessor.json`.
- `num_seeds=N`, `walk_forward_folds=K`로 다중 seed·확장 walk-forward를 돌리고 `metrics.jsonl`에 평균±표준편차 줄이 추가된다.
- 평가·예측은 checkpoint의 scaler·임계값을 그대로 쓴다. checkpoint는 `format_version=3`만 로드하며 이전 형식은 오류로 거부한다(재학습 필요).
- 신호 backtest(`result["backtest"]`): t 봉 종가에 결정하고 **t+1 봉 시가에 체결**(`backtest_execution="next_open"`, 기본)하며 Sharpe·Sortino·MDD·노출·회전을 같은 체결의 B&H와 함께 낸다. 예전 신호 봉 종가 체결은 `backtest_execution="same_close"` 또는 결과의 `backtest_same_close_legacy`로 남아 있다. `backtest_hold="barrier"`는 buy 후 `barrier_horizon`봉 보유 뒤 청산(라벨 의미), `signal_threshold_blocks=N`은 val을 시간순 N블록으로 나눈 블록별 최적 임계값의 중앙값, `signal_threshold_mode="val_sharpe"`는 val backtest Sharpe 최대.

### 리스크 레이어 (CPU로 충분)

```sh
python -m model.risk backtest                      # 3-fold walk-forward -> runs/risk/ (약 2.5분)
python -m model.risk backtest --forecasters ewma har harx hgb ens harnet_x ens2
python -m model.risk fit [--method hgb --out checkpoints/risk_hgb]   # 전체 이력으로 배포용 학습 -> checkpoints/risk/
python -m model.risk predict [--symbols TQQQ]      # 예측 변동성 + 다음 시가 권장 노출(JSON)
python model/predict.py --checkpoint ... --data ... --risk-model checkpoints/risk --risk-symbol AAPL
```

기본값은 `DEFAULT_POLICY`(vt, cap 1.0, h=30, k=0.6, band 0.2, smooth 0.5)와 `DEFAULT_METHOD='har'`다. 기본 체결: 하루 마지막 1h 봉 종가에서 결정해 다음 거래일 시가에 체결한다.

`backtest`의 opt-in 옵션(주지 않으면 기존 결과와 같다):

```sh
python -m model.risk backtest --select calmar          # 정책 격자를 val Calmar(또는 mdd, sortino)로 선택 (기본 sharpe)
python -m model.risk backtest --rebalance bar          # 매 1h 봉 종가 결정 -> 다음 봉 시가 체결 (지표는 일별로 합쳐 계산)
python -m model.risk backtest --cash-rate 0.03 --borrow-rate 0.05   # 연율: (1-노출) 현금 이자, (노출-1) 차입 비용; Sharpe는 현금 이자율 초과분
python -m model.risk backtest --families vt vt15 vt_default         # 정책 계열 선택
```

일 단위 변동성 타깃은 `VolForecaster(..., target_unit='day', horizons=(1, 5, 20))`(horizon = 거래일 수, 하루 마지막 봉 표본)이고 기준 방법은 `har_d`(고전 daily HAR)다.

### 실험 스크립트

```sh
python scripts/vol_exp.py --task vol --feats exog --models baselines harx hgb tf --seeds 0 1 2
python scripts/vol_report.py --strategy                                  # runs/vol/results.jsonl 집계
python scripts/pooled_exp.py quality                                     # 64종목 데이터 품질 -> runs/pooled/quality.csv
python scripts/pooled_exp.py run --set universe --methods harx hgb harnet_x --commonality --tag uni_cm
python scripts/pooled_exp.py report --spec runs/pooled/spec_part1.txt --ref "HAR-X P4" --labels "HAR-X PU cm"
python scripts/pooled_exp.py run --set universe --methods harx hgb --earnings own --tag uni_earn    # 종목별 실적일
python scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4 --tag uni_earn_tf_lr1e4   # Transformer, GPU window gather
python scripts/vol_exp.py --task vol --feats exog --models tf --loader gather   # 기본 --loader index와 결과 동일
python scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-lr 1e-4 --tf-eval-every 4 --tf-patience 6 \n    --tf-seeds 0 1 2 3 4 --tag g_base                                   # 권장 TF: epoch 안 early stopping + 5 seed 앙상블(g_base_sens__tf)
python scripts/gen_report.py --spec runs/gen/spec.txt --ref "1 TF baseline P4, 5 seeds" --out runs/gen/report.md   # 일반화 비교 표
python scripts/pooled_exp.py run --set universe --methods tf --earnings own --tf-grad-accum epoch --tf-lr 1e-3 --tf-epochs 200 --tf-patience 15 --tag a_ep_lr1e-3   # epoch당 1 step(원래 방식), 비교는 docs/experiments.md 8.2
python scripts/daily_vol.py run --set orig --methods har_d har harx hgb harnet harnet_x --tag d4    # 일 단위 변동성
python scripts/daily_vol.py report --runs d4 d64 --out runs/daily_vol/report.md
python scripts/signal_bt.py --data data/alpaca/{AAPL,GOOGL,QQQ,TQQQ}_1h_alpaca_*.csv --folds 3    # 신호 backtest 변형
sh runs/risk_v/run.sh && python scripts/risk_variants_report.py --out runs/risk_v/summary.md       # 오버레이 변형
```

## 테스트

```sh
.venv/Scripts/python.exe -m pytest                  # 저장소 루트, CPU, 합성 데이터, 네트워크 없음
pwsh scripts/test.ps1 [pytest 인자]                  # CUDA를 숨기고 실행 (sh scripts/test.sh도 있음)
```

`tests/test_smoke_pipeline.py`가 합성 CSV로 학습 → checkpoint → 로드 → `evaluate.py` → `predict.py`를 끝까지 돌린다. 리스크 레이어의 기존 출력이 변하지 않는지는 `tests/test_additivity.py`(스냅샷 `tests/data/`)가 확인한다. GPU(AMP bf16) 경로는 테스트하지 않는다.

## 알려진 한계

- 투자 조언이 아니다. 비용은 회전당 5/10bp 고정이며 슬리피지, 시가 체결 불확실성, 세금, 레버리지 ETF(TQQQ)의 실제 괴리는 넣지 않았다. 현금 이자·차입 비용은 옵션이고 기본 0이다.
- 리스크 backtest의 test는 3개 구간·약 4.4년이라 bootstrap CI가 넓다(ΔSharpe 0.2 정도는 검출하기 어렵다). val Calmar/MDD 선택은 test에서 나아지지 않아 기본은 val Sharpe다.
- Transformer 신호 모델은 실데이터(Alpaca 4종목)로 몇 가지 설정을 돌렸지만 edge가 없었고, dense loss·patching·symbol/달력 embedding의 효과는 분리해 입증하지 못했다. 신호 임계값은 val 하나에서 고르므로 val이 짧으면 과적합될 수 있다.
- 리스크 레이어 결정은 기본 하루 1번이다(`--rebalance bar`는 opt-in이며 더 나빴다). 하루 봉 수가 24를 넘는 데이터(15분봉 등)는 세션 순번이 23에서 잘린다. `daily_paths`는 무시하고 `reinit_percent`는 예약 필드이며 쓰이지 않는다.
- exog 실적일 특징의 기본값(`earnings='proxy'`)은 AAPL/GOOGL 외 종목에 AAPL+GOOGL 실적일을 대리값으로 쓴다(기존 결과 재현용). 종목별 실적일(`earnings='own'`)은 opt-in이고 ETF는 계속 대리값을 쓴다. yfinance는 실제 발표일만 주므로 "15거래일 전에는 공지된다"는 가정이 늦게 공지된 경우에 어긋날 수 있다.
- Transformer 변동성 head는 64종목 통합(`model/window_gather.py`로 GPU에서 window gather)에서도 HGB보다 나쁘다. epoch 안 early stopping(`--tf-eval-every 4 --tf-patience 6`)과 5 seed 앙상블을 쓰면 HAR-X는 확실히 이기지만(h7/h30 MSE -6/-13%) HGB보다는 여전히 +5/+6% 나쁘다. 정규화·증강·looped depth·Muon·EMA는 앙상블 위에서 유의한 이득이 없었다(`docs/experiments.md` 8.1절).
