import pandas as pd
import pytest

from finpulse.earnings import COLUMNS, fetch_earnings
from finpulse.eventstudy import prepare_earnings


def test_fetch_earnings_round_trips_through_prepare_earnings(fake_yfinance, yahoo_earnings, tmp_path):
    fake_yfinance["earnings"] = {"TCS.NS": yahoo_earnings, "INFY.NS": yahoo_earnings}
    out, failed = fetch_earnings(["tcs", "INFY.NS"], pause=0)
    assert failed == [] and list(out.columns) == COLUMNS
    assert out["ticker"].tolist() == ["TCS.NS"] * 2 + ["INFY.NS"] * 2

    out.to_csv(tmp_path / "e.csv", index=False)
    raw = pd.read_csv(tmp_path / "e.csv")
    assert raw["earnings_date"].tolist()[:2] == ["2027-01-12 05:00:00-05:00", "2026-10-09 06:00:00-04:00"]
    days = pd.bdate_range("2026-10-01", "2026-10-30")
    prepared = prepare_earnings(raw, days).set_index(["ticker", "edate"])
    row = prepared.loc[("TCS.NS", pd.Timestamp("2026-10-09"))]       # 06:00 New York is the same day in IST
    assert row["surprise"] == pytest.approx(2.27) and row["available"] == pd.Timestamp("2026-10-12")
    assert pd.isna(prepared.loc[("TCS.NS", pd.Timestamp("2027-01-12")), "surprise"])


def test_fetch_earnings_records_and_skips_failed_or_empty_tickers(fake_yfinance, yahoo_earnings):
    fake_yfinance["earnings"] = {"TCS.NS": ConnectionError("simulated outage"), "INFY.NS": yahoo_earnings,
                                 "WIPRO.NS": yahoo_earnings.iloc[:0]}         # ITC.NS: Yahoo returns None
    out, failed = fetch_earnings(["TCS", "INFY", "WIPRO", "ITC"], pause=0)
    assert failed == ["TCS.NS", "WIPRO.NS", "ITC.NS"]
    assert set(out["ticker"]) == {"INFY.NS"} and len(out) == 2
    assert fake_yfinance["calls"] == 3 + 1 + 1 + 1                           # only the outage is retried


def test_fetch_earnings_all_failed_and_unknown_ticker(fake_yfinance):
    out, failed = fetch_earnings(["TCS"], pause=0)
    assert out.empty and list(out.columns) == COLUMNS and failed == ["TCS.NS"]
    with pytest.raises(ValueError):
        fetch_earnings(["AAPL"], pause=0)
