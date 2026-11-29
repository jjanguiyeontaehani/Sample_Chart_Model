"""data/fetch_alpaca.py 테스트. 네트워크 호출 없음(가짜 session 주입)."""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)  # `data.fetch_alpaca` import (model/ 보다 뒤에 둬서 model.py 를 가리지 않는다)

from data import fetch_alpaca as fa  # noqa: E402
from model import ModelConfig  # noqa: E402
from preprocessing import read_price_csv  # noqa: E402


class FakeResp:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code, self._p, self.headers, self.text = status, payload or {}, headers or {}, "err"

    def json(self):
        return self._p


class FakeSession:
    """응답 큐를 순서대로 돌려주고 호출 params 를 기록한다."""

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append(dict(params))
        return self.responses.pop(0)


def bar(ts, px=100.0):
    return {"t": ts, "o": px, "h": px + 1, "l": px - 1, "c": px + 0.5, "v": 1000, "n": 5, "vw": px}


def make_client(responses, sleeps=None):
    s = FakeSession(responses)
    c = fa.AlpacaBarsClient("KEYID-SECRET-1", "SECRET-VALUE-2", session=s,
                            sleep=(sleeps.append if sleeps is not None else (lambda _: None)))
    return c, s


# 2024-01-02(겨울, ET=UTC-5): 09:00 ET=14:00Z ... 15:00 ET=20:00Z, 그리고 정규장 밖 04:00 ET=09:00Z, 16:00 ET=21:00Z
DAY1_REG = [f"2024-01-02T{h:02d}:00:00Z" for h in range(14, 21)]
DAY1_OFF = ["2024-01-02T09:00:00Z", "2024-01-02T21:00:00Z"]


def test_pagination_concatenates_pages():
    c, s = make_client([
        FakeResp(payload={"bars": {"AAPL": [bar(DAY1_REG[0]), bar(DAY1_REG[1])]}, "next_page_token": "tok1"}),
        FakeResp(payload={"bars": {"AAPL": [bar(DAY1_REG[2])]}, "next_page_token": None}),
    ])
    bars = c.fetch_bars("AAPL", pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-02-01", tz="UTC"))
    assert [b["t"] for b in bars] == DAY1_REG[:3]
    assert "page_token" not in s.calls[0] and s.calls[1]["page_token"] == "tok1"
    assert s.calls[0]["adjustment"] == "all" and s.calls[0]["feed"] == "iex" and s.calls[0]["timeframe"] == "1Hour"


def test_429_backoff_then_success_and_retry_after():
    sleeps = []
    c, s = make_client([
        FakeResp(429), FakeResp(429, headers={"Retry-After": "7"}),
        FakeResp(payload={"bars": {"AAPL": [bar(DAY1_REG[0])]}}),
    ], sleeps)
    bars = c.fetch_bars("AAPL", pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-02-01", tz="UTC"))
    assert len(bars) == 1 and sleeps == [2.0, 7.0] and len(s.calls) == 3


def test_429_gives_up_after_max_retries():
    sleeps = []
    c, _ = make_client([FakeResp(429)] * 10, sleeps)
    with pytest.raises(fa.AlpacaHTTPError):
        c.fetch_bars("AAPL", pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-02-01", tz="UTC"))
    assert len(sleeps) == 6


def test_auth_error_does_not_leak_keys():
    c, _ = make_client([FakeResp(403)])
    with pytest.raises(fa.AlpacaHTTPError) as e:
        c.fetch_bars("AAPL", pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-02-01", tz="UTC"))
    assert "KEYID" not in str(e.value) and "SECRET" not in str(e.value)


def test_session_filter_keeps_only_regular_hours_dst_aware():
    summer = ["2024-07-01T08:00:00Z", "2024-07-01T13:00:00Z", "2024-07-01T19:00:00Z", "2024-07-01T20:00:00Z"]
    weekend = ["2024-01-06T15:00:00Z"]  # 토요일
    df = fa.bars_to_frame([bar(t) for t in DAY1_REG + DAY1_OFF + summer + weekend])
    kept = fa.regular_session_only(df)["Date"].dt.strftime("%Y-%m-%d %H").tolist()
    assert kept == [t.replace("T", " ")[:13] for t in DAY1_REG + summer[1:3]]  # 서머: 13~19Z, 겨울: 14~20Z


def test_chunks_split_on_year_and_month_boundaries():
    s, e = pd.Timestamp("2016-06-15", tz="UTC"), pd.Timestamp("2018-02-10", tz="UTC")
    yr = list(fa.chunks(s, e, "year"))
    assert [(a.year, b.year, b.month) for a, b in yr] == [(2016, 2017, 1), (2017, 2018, 1), (2018, 2018, 2)]
    assert yr[0][0] == s and yr[-1][1] == e
    assert all(a < b for a, b in fa.chunks(s, e, "month")) and len(list(fa.chunks(s, e, "month"))) == 21


def test_missing_keys_clear_error_no_leak(monkeypatch, capsys):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "dotenv", None)  # 로컬 .env 가 있어도 로드되지 않게
    with pytest.raises(fa.AlpacaConfigError) as e:
        fa.load_credentials({"ALPACA_SECRET_KEY": "  "})
    assert "ALPACA_API_KEY" in str(e.value) and "ALPACA_SECRET_KEY" in str(e.value)
    assert fa.main(["--symbols", "AAPL", "--start", "2024-01-01", "--end", "2024-01-31"]) == 2
    assert "ALPACA_API_KEY" in capsys.readouterr().err


def test_present_keys_never_printed(tmp_path, capsys):
    c, _ = make_client([FakeResp(payload={"bars": {"AAPL": [bar(t) for t in DAY1_REG]}})])
    fa.main(["--symbols", "aapl", "--start", "2024-01-01", "--end", "2024-01-31", "--out", str(tmp_path)], client=c)
    out = capsys.readouterr()
    assert "KEYID" not in out.out + out.err and "SECRET-VALUE" not in out.out + out.err


def test_end_to_end_csv_loads_through_existing_loader(tmp_path):
    bars = [bar(t, 100 + i) for i, t in enumerate(DAY1_REG + DAY1_OFF)]
    c, _ = make_client([FakeResp(payload={"bars": {"AAPL": bars}})])
    path, added = fa.fetch_symbol(c, "AAPL", "2024-01-01", "2024-01-31", str(tmp_path))
    assert os.path.basename(path) == "AAPL_1h_alpaca_2024-01-01_2024-01-31.csv" and added == 7
    header = open(path, encoding="utf-8").readline().strip()
    assert header == "Date,open,high,low,close,volume"
    assert open(path, encoding="utf-8").readlines()[1].startswith("2024-01-02 14:00:00,")  # 기존 CSV 와 같은 naive UTC 문자열
    df = read_price_csv(path, ModelConfig())
    assert len(df) == 7 and df["Date"].is_monotonic_increasing and df["Date"].dt.tz is None
    assert {"close", "volume"} <= set(df.columns) and df["close"].iloc[0] == 100.5


def test_all_hours_option_keeps_off_session(tmp_path):
    c, _ = make_client([FakeResp(payload={"bars": {"AAPL": [bar(t) for t in DAY1_REG + DAY1_OFF]}})])
    _, added = fa.fetch_symbol(c, "AAPL", "2024-01-01", "2024-01-31", str(tmp_path), session_only=False)
    assert added == 9


def test_incremental_resume_only_fetches_after_last_and_dedupes(tmp_path):
    c1, _ = make_client([FakeResp(payload={"bars": {"AAPL": [bar(t) for t in DAY1_REG]}})])
    p1, _ = fa.fetch_symbol(c1, "AAPL", "2024-01-01", "2024-01-03", str(tmp_path))
    day2 = [f"2024-01-03T{h:02d}:00:00Z" for h in range(14, 21)]
    # 서버가 마지막 봉을 중복해서 돌려줘도 dedupe 되어야 한다
    c2, s2 = make_client([FakeResp(payload={"bars": {"AAPL": [bar(DAY1_REG[-1])] + [bar(t) for t in day2]}})])
    p2, added = fa.fetch_symbol(c2, "AAPL", "2024-01-01", "2024-01-04", str(tmp_path))
    assert s2.calls[0]["start"] == "2024-01-02T20:00:01Z"  # 마지막 타임스탬프 직후부터
    assert added == 7 and len(pd.read_csv(p2)) == 14 and pd.read_csv(p2)["Date"].is_unique
    assert not os.path.exists(p1) and os.path.basename(p2).endswith("_2024-01-04.csv")


def test_no_resume_refetches_everything(tmp_path):
    c1, _ = make_client([FakeResp(payload={"bars": {"AAPL": [bar(t) for t in DAY1_REG]}})])
    fa.fetch_symbol(c1, "AAPL", "2024-01-01", "2024-01-31", str(tmp_path))
    c2, s2 = make_client([FakeResp(payload={"bars": {"AAPL": [bar(t) for t in DAY1_REG[:3]]}})])
    p, _ = fa.fetch_symbol(c2, "AAPL", "2024-01-01", "2024-01-31", str(tmp_path), resume=False)
    assert s2.calls[0]["start"] == "2024-01-01T00:00:00Z" and len(pd.read_csv(p)) == 3
