import sys
import types

import pytest


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Retries never actually wait in tests."""
    monkeypatch.setattr("finpulse.retry.time.sleep", lambda s: None)


@pytest.fixture
def fake_yfinance(monkeypatch):
    """Install a stand-in ``yfinance`` module so no test touches the network."""
    mod = types.ModuleType("yfinance")
    state = {"news": [], "errors": 0, "calls": 0, "download": None, "symbols": None, "kwargs": {}, "earnings": {}}

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def news(self):
            state["calls"] += 1
            if state["errors"] > 0:
                state["errors"] -= 1
                raise ConnectionError("simulated outage")
            return state["news"]

        def get_earnings_dates(self, limit=12):
            """``state["earnings"]`` maps a symbol to a frame, or to an exception to raise."""
            state["calls"] += 1
            result = state["earnings"].get(self.symbol)
            if isinstance(result, Exception):
                raise result
            return result

    def download(tickers, *args, **kwargs):
        state["calls"] += 1
        state["symbols"], state["kwargs"] = list(tickers), kwargs
        return state["download"]

    mod.Ticker = Ticker
    mod.download = download
    monkeypatch.setitem(sys.modules, "yfinance", mod)
    return state


@pytest.fixture
def yahoo_earnings():
    """Two releases shaped like ``yfinance.Ticker.get_earnings_dates`` output (one still to come)."""
    import pandas as pd

    idx = pd.DatetimeIndex(["2027-01-12 05:00", "2026-10-09 06:00"], tz="America/New_York",
                           name="Earnings Date")
    return pd.DataFrame({"EPS Estimate": [36.1, 35.2], "Reported EPS": [None, 36.0],
                         "Surprise(%)": [None, 2.27]}, index=idx)
