# 데이터

## Alpaca 1h 수집 (`data/fetch_alpaca.py`)

yfinance 1h는 최근 730일만 주므로 2016년~현재 시간봉은 Alpaca Market Data REST(`/v2/stocks/bars`, `requests`)로 받는다. 테스트는 모두 HTTP mock이다.

```sh
uv pip install --python .venv/Scripts/python.exe -r pyproject.toml --extra alpaca
python -m data.fetch_alpaca --symbols AAPL GOOGL TQQQ QQQ --start 2016-01-01 --end today --out data/alpaca
```

**키**: alpaca.markets 가입 → Paper Trading 계정 → API Keys(무료, 입금 불필요). `.env.example`을 `.env`로 복사해 `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`를 채운다(`--env-file PATH`로 다른 위치 지정, 실제 환경변수가 우선). 키는 출력·로그·예외에 넣지 않는다.

- **봉 정의**: 기본 `--timeframe 1h`는 30분봉을 받아 **09:30 ET 기준 정규장 1시간봉**으로 묶는다(09:30-10:30 … 14:30-15:30, 15:30-16:00 반봉 → 하루 7봉; 13:00 조기 폐장일은 4봉). open=첫 값, high=최대, low=최소, close=마지막, volume=합. `--timeframe 1Hour`는 Alpaca 원본 정시 정렬 봉이며 파일 태그가 `1hclock`이라 섞이지 않는다.
- **라벨**: `Date`는 봉 시작 시각을 UTC로 바꿔 시 단위로 내린 tz 없는 문자열이다(09:30 ET 봉 → 13:00/14:00 UTC). yfinance CSV와 같은 규칙이라 로더가 두 출처를 똑같이 다룬다.
- **출력**: `{out}/{SYMBOL}_1h_alpaca_{start}_{end}.csv`, 열 `Date,open,high,low,close,volume`(`--end`는 포함 날짜, `today` 가능).
- **옵션**: `--feed sip|iex`(기본 `sip`; 무료 플랜도 15분 이전 SIP 과거 데이터 허용, `iex`는 2016년 데이터가 없고 거래량이 작다), `--adjustment all|split|dividend|raw`(기본 `all`), `--include-extended`(=`--all-hours`, `1Hour`에서만), `--refresh`(=`--no-resume`).
- **동작**: 연 단위로 나눠 `next_page_token`으로 이어 받고, 429/5xx는 지수 백오프(`Retry-After` 존중, 최대 6회). SIP 요청이 최근 15분 때문에 403이면 끝 시각을 지금-16분으로 줄여 한 번 재요청한다. 이어받기는 같은 symbol/start 파일의 **마지막 거래일 전체를 버리고** 그날 00:00 ET부터 다시 받아 합친다.

**주의**
- `adjustment=all`은 받은 시점 기준 보정이다. 이어받은 뒤 새 분할/배당이 생기면 과거 구간과 기준이 어긋나므로 **분할·배당 뒤에는 `--refresh`로 전체를 다시 받는다**(TQQQ처럼 분할이 잦은 종목 특히).
- yfinance 1h CSV(`data/*.csv`)는 배당 보정이 없고 받은 시점의 분할 기준이라 `all` 파일과 가격이 다르다(AAPL 배당 몫 약 0.44%, TQQQ 2025-11 2:1 분할 → 2배). **한 실험에서 두 출처를 섞지 않는다.** `--adjustment split`으로 받으면 봉 내용은 거의 같다(close 차이 중앙값 0%).
- 조기 폐장일의 12:30-13:00 반봉은 Alpaca 파일에만 있다. 조기 폐장 규칙(7/3·12/24 월~목, 추수감사절 다음 날)은 모듈 안에 있고 그 밖의 임시 단축 거래는 반영하지 않는다.

## yfinance CSV와 `parse_chart.ipynb`

`data/*.csv`의 작은 예제 파일(AAPL·GOOGL·TQQQ·QQQ 1h 2023-08~2025-08, QQQ 일봉)은 yfinance에서 받은 것이고 코드·테스트는 읽지 않는다. 중복이던 `TQQQ_..._2025-08-14 copy.csv`와 짧은 `QQQ_1h_2023-08-02_2025-07-01.csv`는 삭제했다. 예전 notebook 버그로 TQQQ CSV의 `tb_return` 8행(2024-07-30~2025-04-09, buy 라벨)에 비율 대신 장벽 가격(51-68)이 들어 있던 것은 `/ close`로 고쳤다(라벨은 그대로, 기본 로더는 라벨을 다시 계산하므로 결과 무관). notebook은 CSV를 새로 받거나 triple-barrier 라벨 파라미터를 탐색할 때만 쓴다(`--extra notebook`, 저장소 루트에서 실행). 로더가 원시 OHLCV에서 feature와 라벨을 다시 계산하므로 기존 CSV를 그대로 써도 된다. 절차: cell 1에서 `symbol`/`resolution`/`from_date`/`to_date` 지정 → cell 0 → 1 → 2(다운로드·`data/{symbol}_{resolution}_{from}_{to}.csv` 저장) → 4(라벨 탐색, `labels`·`tb_return` 열 추가).

## 64종목 universe (`model/pooled.py`)

원래 4종목(AAPL GOOGL QQQ TQQQ)에 대형주 51개와 ETF 9개를 더한 64종목. Alpaca SIP, adjustment=all, 09:30 기준 1h, 2016-01-04~2026-11-27, 종목당 19,114-19,128봉.

- tech: MSFT AMZN NVDA META AVGO ORCL ADBE CRM CSCO INTC AMD QCOM TXN
- comm: NFLX DIS CMCSA VZ T
- fin: JPM BAC WFC GS MS C V MA AXP
- health: JNJ UNH PFE MRK ABBV LLY TMO ABT
- staples: WMT PG KO PEP COST
- discretionary: HD MCD NKE SBUX
- energy/industrial: XOM CVX CAT BA HON UNP LMT
- ETF: SPY IWM XLK XLF XLE XLV XLY TLT GLD

```sh
python -m data.fetch_alpaca --symbols <model.pooled.UNIVERSE 전부> --start 2016-01-01 --end <날짜> --out data/alpaca
python scripts/pooled_exp.py quality        # -> runs/pooled/quality.csv
```

모든 종목이 2016-01-04부터 있다. META는 Alpaca가 전체 이력을 META로 준다. BRK.B 같은 점 표기 티커는 일부러 뺐다. 중복 봉·NaN은 없다. NYSE 상장 종목은 2021-10-25와 2022-03-08에 SIP 봉이 6-7개씩(종목당 최대 14봉) 빠져 있어 직전 종가의 평평한 봉(수익률 0)으로 채웠다. 상장이 늦거나 결측이 많은 종목을 빼는 규칙은 `align_universe`에 있다.

## exogenous 특징 (`data/exog.py`)

```sh
python -m data.exog fetch [--env-file PATH] [--end DATE] [--skip-alpaca]   # -> data/exog/ (git 제외)
python -m data.exog earnings [--symbols ...] [--refresh]                   # 실적일 캐시 (기본 64종목)
```

시장 ETF 1h(SPY QQQ IWM TLT HYG UUP GLD XLK VIXY, Alpaca), 일별 ^VIX/^VIX9D/^VIX3M·실적일(yfinance), FOMC·CPI 일정(코드에 목록과 출처). 인과성: ETF는 같은 봉(종가 시점에 알려짐, 결측은 forward-fill), 일별 VIX는 **하루 지연**(D일 봉은 D-1 종가), FOMC·CPI는 미리 공지된 날짜, 실적일은 장 마감 후 발표면 다음 거래일이고 남은 일수는 15거래일로 상한. 실적일 특징은 기본(`earnings='proxy'`)으로 AAPL/GOOGL 외 종목에 AAPL+GOOGL 실적일을 대리값으로 쓰고, `earnings='own'`(`risk.feature_frame(..., earnings='own')`, `scripts/pooled_exp.py run --earnings own`)이면 각 종목의 `data/exog/earnings_<SYM>.csv`를 쓴다.

실적일 범위(yfinance `get_earnings_dates(limit=100)`, 2026-11 기준): 개별주 53종목 모두 2016-01 이전부터 덮는다(종목당 57-100행, 가장 늦게 시작하는 ABBV 2013-03, META 2012-07). 2016-2026에서 발표 간격이 120일을 넘는 곳은 COST(133일)·PEP(139일) 각 1번(한 분기 누락 추정). ETF 11종(QQQ TQQQ SPY IWM XLK XLF XLE XLV XLY TLT GLD)은 실적일이 없어 대리값을 쓴다. yfinance는 실제 발표일만 주고 일정이 언제 공지됐는지는 없다. 대형주는 보통 2-4주 전에 공지하므로 남은 일수를 15거래일에서 자르지만, 더 늦게 공지되거나 바뀐 일정은 약간의 미래 정보가 될 수 있다. `tests/test_vol_exog.py`가 미래 값을 바꿔도 과거 특징이 그대로인지 확인한다. exog 캐시가 가격 데이터보다 오래되면 `python -m model.risk predict`가 `warning`을 붙인다.
