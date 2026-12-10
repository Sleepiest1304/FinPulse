"""Daily price download from Yahoo Finance (via yfinance)."""
from __future__ import annotations

import pandas as pd

from finpulse.config import validate_ticker
from finpulse.retry import retry


@retry(attempts=3, base_delay=2.0)
def fetch_prices(tickers: list[str], start: str, end: str | None = None,
                 index: str | None = None) -> pd.DataFrame:
    """Daily (split/dividend-adjusted) closes, one column per ticker.

    ``index`` adds one Yahoo index symbol such as ``^NSEI``. It is not a Nifty 50
    ticker, so it skips that check, but it must start with ``^``.
    """
    import yfinance as yf

    tickers = [validate_ticker(t) for t in tickers]
    if not tickers:
        return pd.DataFrame()
    if index is not None:
        if not index.startswith("^"):
            raise ValueError(f"Not an index symbol: {index!r}")
        tickers.append(index)
    df = yf.download(tickers, start=start, end=end, auto_adjust=True,
                     progress=False, group_by="column", threads=True)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        closes = df["Close"]
    else:  # single ticker, flat columns
        closes = df[["Close"]].rename(columns={"Close": tickers[0]})
    closes = closes.dropna(how="all")
    closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
    return closed_sessions(closes)


def closed_sessions(closes: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Keep only rows that are closing prices of a completed NSE session.

    Yahoo adds two kinds of row that are not. Today's row is a live price until
    the close settles, so it is dropped before 16:00 IST. On a market holiday
    Yahoo can repeat the previous closes; a row in which no price differs from
    the row above (two or more symbols) is such a repeat and is dropped.
    """
    now = now or pd.Timestamp.now(tz="Asia/Kolkata")
    if len(closes) and closes.index[-1] == now.tz_localize(None).normalize() and now.hour < 16:
        closes = closes.iloc[:-1]
    if closes.shape[1] > 1:
        repeat = (closes.eq(closes.shift()) | closes.isna()).all(axis=1)
        closes = closes[~repeat]
    return closes
