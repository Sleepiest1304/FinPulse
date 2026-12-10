import pandas as pd
import pytest

from finpulse.prices import closed_sessions, fetch_prices


def test_fetch_prices_multi_ticker(fake_yfinance):
    idx = pd.to_datetime(["2026-11-02", "2026-11-03"])
    cols = pd.MultiIndex.from_product([["Close", "Open"], ["TCS.NS", "INFY.NS"]])
    fake_yfinance["download"] = pd.DataFrame([[1, 2, 0, 0], [3, 4, 0, 0]], index=idx, columns=cols)
    out = fetch_prices(["TCS.NS", "INFY.NS"], start="2026-11-01")
    assert list(out.columns) == ["TCS.NS", "INFY.NS"]
    assert out.loc["2026-11-03", "INFY.NS"] == 4


def test_fetch_prices_single_flat_and_empty(fake_yfinance):
    idx = pd.to_datetime(["2026-11-02"])
    fake_yfinance["download"] = pd.DataFrame({"Close": [10.0], "Open": [9.0]}, index=idx)
    assert list(fetch_prices(["TCS"], start="2026-11-01").columns) == ["TCS.NS"]
    fake_yfinance["download"] = pd.DataFrame()
    assert fetch_prices(["TCS"], start="2026-11-01").empty


def test_fetch_prices_adds_index_without_loosening_ticker_check(fake_yfinance):
    idx = pd.to_datetime(["2026-11-02", "2026-11-03"])
    cols = pd.MultiIndex.from_product([["Close"], ["TCS.NS", "^NSEI"]])
    fake_yfinance["download"] = pd.DataFrame([[1.0, 100.0], [2.0, 101.0]], index=idx, columns=cols)
    out = fetch_prices(["TCS"], start="2025-11-01", index="^NSEI")
    assert fake_yfinance["symbols"] == ["TCS.NS", "^NSEI"]
    assert list(out.columns) == ["TCS.NS", "^NSEI"]
    calls = fake_yfinance["calls"]
    with pytest.raises(ValueError, match="Unknown Nifty 50 ticker"):
        fetch_prices(["^NSEI"], start="2025-11-01")
    with pytest.raises(ValueError, match="Not an index symbol"):
        fetch_prices(["TCS"], start="2025-11-01", index="AAPL")
    assert fake_yfinance["calls"] == calls      # neither reached the network


def test_closed_sessions_drops_todays_row_until_the_close_has_settled():
    days = pd.to_datetime(["2026-12-08", "2026-12-09", "2026-12-10"])
    px = pd.DataFrame({"TCS.NS": [1.0, 2.0, 3.0], "INFY.NS": [5.0, 6.0, 7.0]}, index=days)
    during = pd.Timestamp("2026-12-10 11:46", tz="Asia/Kolkata")
    assert list(closed_sessions(px, during).index) == list(days[:2])
    assert closed_sessions(px, pd.Timestamp("2026-12-10 16:00", tz="Asia/Kolkata")).equals(px)
    assert closed_sessions(px, pd.Timestamp("2026-12-11 09:00", tz="Asia/Kolkata")).equals(px)
    assert closed_sessions(px.iloc[:0], during).empty


def test_closed_sessions_drops_a_holiday_row_that_repeats_the_previous_closes():
    days = pd.to_datetime(["2026-01-14", "2026-01-15", "2026-01-16"])
    nan = float("nan")
    px = pd.DataFrame({"TCS.NS": [1.0, 1.0, 2.0], "INFY.NS": [5.0, 5.0, 5.0], "^NSEI": [9.0, nan, 9.5]},
                      index=days)
    later = pd.Timestamp("2026-03-01 12:00", tz="Asia/Kolkata")
    assert list(closed_sessions(px, later).index) == [days[0], days[2]]     # INFY flat on a real day is kept
    assert len(closed_sessions(px[["INFY.NS"]], later)) == 3              # one symbol: no way to tell
