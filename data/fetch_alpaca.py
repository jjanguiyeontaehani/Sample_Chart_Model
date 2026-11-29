"""Alpaca Market Data 시간봉(1h) 수집기. yfinance(최근 730일 제한) 대신 2016년~현재 데이터를 받는다.

사용(저장소 루트):
    python -m data.fetch_alpaca --symbols AAPL GOOGL TQQQ --start 2016-01-01 --end today --out data

설계 결정
- 공식 SDK(alpaca-py) 대신 ``requests`` 로 REST(``GET /v2/stocks/bars``)를 직접 호출한다. 의존성이 가볍고
  (alpaca-py는 pydantic 등을 끌어온다), 429/페이지네이션/재시도를 직접 제어하며 HTTP 계층만 mock 하면 테스트된다.
- 키는 환경변수 ``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY`` 에서만 읽는다(.env 는 python-dotenv가 있으면 로드).
  키 값은 출력/로그/예외 메시지에 넣지 않는다.

출력 규약(기존 yfinance CSV = parse_chart.ipynb 와 동일)
- 열: ``Date,open,high,low,close,volume`` (model/preprocessing.py ``read_price_csv`` 가 읽는 원시 OHLCV; 라벨/지표는
  로더가 다시 계산하므로 저장하지 않는다).
- ``Date`` 는 UTC 기준 봉 시작 시각, 'YYYY-MM-DD HH:MM:SS' tz 없는 문자열(기존 파일과 동일; 내부에서는 tz-aware UTC).
- 파일명: ``{SYMBOL}_1h_alpaca_{start}_{end}.csv`` — yfinance 파일과 섞이지 않는다.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import pandas as pd

BASE_URL = "https://data.alpaca.markets/v2/stocks/bars"
COLUMNS = ["Date", "open", "high", "low", "close", "volume"]
MARKET_TZ = "America/New_York"
SOURCE_TAG = "alpaca"
TIMEFRAME_TAG = {"1Hour": "1h"}
_END_RX = re.compile(r"_(\d{4}-\d{2}-\d{2})\.csv$")


class AlpacaConfigError(RuntimeError):
    """키 누락 등 설정 오류(메시지에 비밀값을 넣지 않는다)."""


class AlpacaHTTPError(RuntimeError):
    pass


def load_credentials(env: Optional[Dict[str, str]] = None) -> Tuple[str, str]:
    """환경변수(필요하면 .env)에서 키를 읽는다. 없으면 어떤 변수가 빠졌는지만 알린다."""
    if env is None:
        try:
            from dotenv import load_dotenv  # 선택 의존성

            load_dotenv()
        except ImportError:
            pass
        env = os.environ
    key, secret = env.get("ALPACA_API_KEY", "").strip(), env.get("ALPACA_SECRET_KEY", "").strip()
    missing = [n for n, v in (("ALPACA_API_KEY", key), ("ALPACA_SECRET_KEY", secret)) if not v]
    if missing:
        raise AlpacaConfigError(
            f"Alpaca 키가 없습니다: 환경변수 {', '.join(missing)} 을(를) 설정하세요 "
            "(.env.example 참고, README 'Alpaca 시간봉 수집' 절)."
        )
    return key, secret


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def resolve_end(end: str, now: Optional[datetime] = None) -> pd.Timestamp:
    """'today' = 지금-16분(무료 SIP 15분 지연 제한 회피); 날짜 = 그 날 끝(다음날 00:00 UTC, 미래면 지금-16분)."""
    cap = _utc(now or datetime.now(timezone.utc)) - timedelta(minutes=16)
    if end == "today":
        return cap
    return min(_utc(end) + pd.Timedelta(days=1), cap)


def chunks(start: pd.Timestamp, end: pd.Timestamp, unit: str = "year") -> Iterator[Tuple[pd.Timestamp, pd.Timestamp]]:
    """[start, end) 를 달력 연/월 경계로 자른다."""
    cur = start
    while cur < end:
        floor = cur.normalize()
        if unit == "month":
            nxt = floor.replace(day=1) + pd.DateOffset(months=1)
        else:
            nxt = floor.replace(month=1, day=1) + pd.DateOffset(years=1)
        nxt = min(nxt, end)
        yield cur, nxt
        cur = nxt


class AlpacaBarsClient:
    """얇은 REST 클라이언트: 페이지네이션 + 429/5xx 지수 백오프. ``session``/``sleep`` 은 테스트에서 주입."""

    def __init__(self, key: str, secret: str, session=None, sleep: Callable[[float], None] = time.sleep,
                 max_retries: int = 6, backoff: float = 2.0, base_url: str = BASE_URL):
        if session is None:
            import requests  # 선택 의존성: uv pip install -r pyproject.toml --extra alpaca

            session = requests.Session()
        self._session = session
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self._sleep, self._max_retries, self._backoff, self._url = sleep, max_retries, backoff, base_url

    def _get(self, params: Dict[str, object]) -> dict:
        for attempt in range(self._max_retries + 1):
            resp = self._session.get(self._url, headers=self._headers, params=params, timeout=30)
            status = resp.status_code
            if status == 200:
                return resp.json()
            if status in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                delay = self._backoff * (2 ** attempt)
                try:
                    ra = (getattr(resp, "headers", None) or {}).get("Retry-After")
                    delay = float(ra) if ra is not None else delay
                except (TypeError, ValueError):
                    pass
                self._sleep(min(delay, 120.0))
                continue
            if status in (401, 403):
                raise AlpacaHTTPError(f"Alpaca 인증 실패(HTTP {status}): 키/권한(feed 구독)을 확인하세요.")
            raise AlpacaHTTPError(f"Alpaca 요청 실패: HTTP {status} {str(getattr(resp, 'text', ''))[:200]}")
        raise AlpacaHTTPError("재시도 한도 초과")  # pragma: no cover

    def fetch_bars(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp, timeframe: str = "1Hour",
                   adjustment: str = "all", feed: str = "iex", limit: int = 10000) -> List[dict]:
        params: Dict[str, object] = {
            "symbols": symbol, "timeframe": timeframe, "adjustment": adjustment, "feed": feed,
            "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": limit, "sort": "asc",
        }
        out: List[dict] = []
        while True:
            data = self._get(params)
            out.extend((data.get("bars") or {}).get(symbol, []))
            token = data.get("next_page_token")
            if not token:
                return out
            params = {**params, "page_token": token}


def bars_to_frame(bars: Sequence[dict]) -> pd.DataFrame:
    """API 봉 -> 기존 스키마 DataFrame(Date 는 tz-aware UTC)."""
    if not bars:
        df = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})
        df["Date"] = pd.to_datetime(df["Date"], utc=True)
        return df
    df = pd.DataFrame(list(bars)).rename(
        columns={"t": "Date", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    return df[COLUMNS]


def regular_session_only(df: pd.DataFrame) -> pd.DataFrame:
    """미국 정규장 봉만 남긴다: 뉴욕 시각 평일, 봉 시작 시(hour) 9..15.

    Alpaca 1Hour 봉은 시계 정렬(09:00,10:00..15:00 ET). 기존 yfinance CSV(09:30 시작 봉을 floor('h'))도
    UTC 로 환산하면 13~20시(서머 13~19시)로 같은 시(hour) 라벨이다.
    """
    et = df["Date"].dt.tz_convert(MARKET_TZ)
    return df[(et.dt.day_of_week < 5) & (et.dt.hour >= 9) & (et.dt.hour <= 15)]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=COLUMNS).drop_duplicates(subset="Date", keep="last")
    return df.sort_values("Date").reset_index(drop=True)


def write_csv(df: pd.DataFrame, path: str) -> None:
    out = df.copy()
    out["Date"] = out["Date"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out.to_csv(path, index=False)


def read_existing(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    return df[COLUMNS]


def output_path(out_dir: str, symbol: str, start: str, end_label: str, timeframe: str = "1Hour") -> str:
    return os.path.join(out_dir, f"{symbol}_{TIMEFRAME_TAG[timeframe]}_{SOURCE_TAG}_{start}_{end_label}.csv")


def find_existing(out_dir: str, symbol: str, start: str, timeframe: str = "1Hour") -> Optional[str]:
    """같은 symbol/start 의 기존 alpaca 파일 중 end 가 가장 늦은 것(이어받기 대상)."""
    pat = os.path.join(out_dir, f"{symbol}_{TIMEFRAME_TAG[timeframe]}_{SOURCE_TAG}_{start}_*.csv")
    found = sorted((m.group(1), p) for p in glob.glob(pat) if (m := _END_RX.search(p)))
    return found[-1][1] if found else None


def fetch_symbol(client: AlpacaBarsClient, symbol: str, start: str, end: str, out_dir: str, *,
                 timeframe: str = "1Hour", adjustment: str = "all", feed: str = "iex",
                 session_only: bool = True, chunk: str = "year", resume: bool = True,
                 now: Optional[datetime] = None) -> Tuple[str, int]:
    """한 종목을 받아 CSV 로 저장. (경로, 새로 추가된 행 수) 반환."""
    end_ts = resolve_end(end, now)
    end_label = end_ts.strftime("%Y-%m-%d") if end == "today" else end
    start_ts = _utc(start)
    old_path = find_existing(out_dir, symbol, start, timeframe) if resume else None
    old = pd.DataFrame()
    if old_path:
        old = read_existing(old_path)
        if len(old):
            start_ts = max(start_ts, old["Date"].max() + pd.Timedelta(seconds=1))
    frames = []
    for a, b in chunks(start_ts, end_ts, chunk):
        df = bars_to_frame(client.fetch_bars(symbol, a, b, timeframe, adjustment, feed))
        if session_only and len(df):
            df = regular_session_only(df)
        if len(df):
            frames.append(df)
    parts = ([old] if len(old) else []) + frames
    if not parts:
        print(f"{symbol}: 받은 봉이 없습니다(기간/feed 확인). 파일을 쓰지 않았습니다.", file=sys.stderr)
        return output_path(out_dir, symbol, start, end_label, timeframe), 0
    merged = clean(pd.concat(parts, ignore_index=True))
    path = output_path(out_dir, symbol, start, end_label, timeframe)
    write_csv(merged, path)
    if old_path and os.path.abspath(old_path) != os.path.abspath(path):
        os.remove(old_path)  # 이 도구가 만든 이전 end 이름 파일만 정리
    return path, len(merged) - len(old)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Alpaca 1h bar fetcher (yfinance 와 다른 파일명/출처 태그).")
    p.add_argument("--symbols", nargs="+", required=True)
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", default="today", help="YYYY-MM-DD 또는 today")
    p.add_argument("--out", default="data", help="출력 디렉터리")
    p.add_argument("--timeframe", default="1Hour", choices=sorted(TIMEFRAME_TAG))
    p.add_argument("--adjustment", default="all", choices=["raw", "split", "dividend", "all"],
                   help="all = 분할+배당 보정(기본; yfinance auto_adjust 와 같은 기준)")
    p.add_argument("--feed", default="iex", choices=["iex", "sip"], help="무료 플랜은 iex, sip 은 유료")
    p.add_argument("--all-hours", action="store_true", help="정규장 필터를 끈다(프리/애프터 포함)")
    p.add_argument("--chunk", default="year", choices=["year", "month"])
    p.add_argument("--no-resume", action="store_true", help="기존 파일을 무시하고 처음부터 다시 받는다")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, client: Optional[AlpacaBarsClient] = None) -> int:
    a = parse_args(argv)
    if client is None:
        try:
            client = AlpacaBarsClient(*load_credentials())
        except AlpacaConfigError as e:
            print(f"오류: {e}", file=sys.stderr)
            return 2
    for sym in a.symbols:
        path, added = fetch_symbol(client, sym.upper(), a.start, a.end, a.out, timeframe=a.timeframe,
                                   adjustment=a.adjustment, feed=a.feed, session_only=not a.all_hours,
                                   chunk=a.chunk, resume=not a.no_resume)
        print(f"{sym}: +{added} rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
