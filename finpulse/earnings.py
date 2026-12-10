"""Earnings dates and EPS surprise from Yahoo Finance (via yfinance)."""
from __future__ import annotations

import logging
import time

import pandas as pd

from finpulse.config import validate_ticker
from finpulse.retry import retry

log = logging.getLogger(__name__)

COLUMNS = ["earnings_date", "EPS Estimate", "Reported EPS", "Surprise(%)", "ticker"]


@retry(attempts=3, base_delay=2.0)
def _raw_earnings(ticker: str, limit: int) -> pd.DataFrame | None:
    import yfinance as yf  # imported lazily so tests can patch it

    return yf.Ticker(ticker).get_earnings_dates(limit=limit)


def fetch_earnings(tickers: list[str], pause: float = 1.0,
                   limit: int = 16) -> tuple[pd.DataFrame, list[str]]:
    """Earnings releases for ``tickers``, in the layout ``eventstudy.prepare_earnings`` reads.

    Returns the rows and the list of tickers that failed after retries or came
    back empty; those are logged and skipped. ``earnings_date`` keeps Yahoo's
    timezone, so it is written to CSV with its UTC offset.
    """
    frames, failed = [], []
    for i, ticker in enumerate([validate_ticker(t) for t in tickers]):
        if i and pause:
            time.sleep(pause)  # be polite to Yahoo
        try:
            raw = _raw_earnings(ticker, limit)
            if raw is None or raw.empty:
                raise ValueError("no earnings dates returned")
            frames.append(raw.rename_axis("earnings_date").reset_index().assign(ticker=ticker)[COLUMNS])
        except Exception as exc:  # network failure after retries, no data, or a changed layout
            log.error("%s: earnings fetch failed: %s", ticker, exc)
            failed.append(ticker)
    earnings = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return earnings, failed
