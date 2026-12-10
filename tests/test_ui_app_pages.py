import socket
import sys
import types

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")

import streamlit as st
from streamlit.testing.v1 import AppTest

from finpulse import storage
from finpulse.config import DB_PATH, FINBERT_MODEL, NIFTY50, ROOT
from finpulse.sentiment import probs_to_results
from ui import cache

DAYS = pd.bdate_range("2026-11-24", "2026-12-09")       # 12 trading days, Tuesday to Wednesday
LABELS = {0: "positive", 1: "negative", 2: "neutral"}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Replaces conftest's fixture: AppTest waits for the script thread with time.sleep,
    so only the retry helper gets a clock that does not wait."""
    monkeypatch.setattr("finpulse.retry.time", types.SimpleNamespace(sleep=lambda s: None))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the page tried to use the network")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(autouse=True)
def fresh_caches():
    """st.cache_data / st.cache_resource outlive an AppTest run, so start each test empty."""
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture(autouse=True)
def stub_model(monkeypatch):
    """FinBERT stand-in: 'gain' reads positive, 'loss' negative, anything else neutral."""
    def score(texts):
        probs = [[0.7, 0.1, 0.2] if "gain" in t else [0.1, 0.7, 0.2] if "loss" in t
                 else [0.2, 0.2, 0.6] for t in texts]
        return probs_to_results(np.array(probs), LABELS)

    monkeypatch.setattr(cache, "load_model", lambda: "stub")
    monkeypatch.setattr(cache, "get_sentiment", score)


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    """Temporary database for every test. The storage functions bound DB_PATH as a default
    argument at import, so FINPULSE_DB is too late here; redirect the connection instead.
    Also checks that the real database is the same file afterwards."""
    def stamp():
        return (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns) if DB_PATH.exists() else None

    path, connect, before = tmp_path / "t.db", storage.connect, stamp()
    monkeypatch.setattr(storage, "connect", lambda _=None: connect(path))
    yield path
    assert stamp() == before


@pytest.fixture
def seeded(db):
    """Four RELIANCE and three TCS headlines, one per trading day from 1 December, 11:30 IST."""
    def row(ticker, day, score):
        return {"ticker": ticker, "title": f"{ticker} note {day}", "publisher": "Wire", "link": None,
                "published_at": f"2026-12-{day:02d}T06:00:00+00:00",
                "label": "positive" if score > 0 else "negative", "confidence": 0.8,
                "p_positive": max(score, 0), "p_negative": max(-score, 0),
                "p_neutral": 1 - abs(score), "score": score}

    rows = [row("RELIANCE.NS", d, s) for d, s in ((1, 0.6), (2, -0.4), (3, 0.2), (4, -0.5))]
    rows += [row("TCS.NS", d, s) for d, s in ((1, -0.3), (2, 0.5), (3, 0.1))]
    assert storage.save_scored(rows, "stub", db) == 7
    return db


def item(title):
    """One headline in yfinance's nested payload shape."""
    return {"content": {"title": title, "pubDate": "2026-12-09T06:00:00Z",
                        "provider": {"displayName": "Wire"},
                        "canonicalUrl": {"url": "https://example.com/story"}}}


NEWS = [item(t) for t in ("Retail arm gains share", "Margins gain on lower costs",
                          "Oil unit reports a loss", "Board meets on Friday")]


def closes(days=DAYS):
    """What yfinance.download returns for the two seeded tickers."""
    step = np.arange(len(days))
    return pd.DataFrame({("Close", "RELIANCE.NS"): 100.0 + step + 3 * (step % 2),
                         ("Close", "TCS.NS"): 300.0 - step + 5 * (step % 3)}, index=days)


def run(page: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / "ui" / "pages" / page), default_timeout=30).run()
    assert not at.exception
    return at


def fetch(at: AppTest) -> AppTest:
    at.button[0].click().run()
    assert not at.exception
    return at


def test_home_shows_selector_and_stored_history(seeded, fake_yfinance):
    at = run("home.py")
    assert at.title[0].value == "FinPulse: Nifty 50 News Sentiment"
    assert "not financial advice" in at.markdown[0].value
    assert at.selectbox[0].value == "RELIANCE.NS"
    assert at.selectbox[0].options == [t.removesuffix(".NS") for t in NIFTY50]
    assert at.button[0].label == "Fetch & score headlines"
    assert at.checkbox[0].value is False
    assert at.subheader[0].value == "Stored history: RELIANCE"
    assert at.caption[0].value == "4 headlines from 2026-12-01 to 2026-12-04 (IST dates)"
    assert len(at.get("vega_lite_chart")) == 1
    assert list(at.dataframe[0].value["score"]) == [-0.5, 0.2, -0.4, 0.6]       # newest first
    assert not at.metric and not at.info
    assert fake_yfinance["calls"] == 0              # nothing is fetched before the button


def test_home_fetch_scores_headlines_without_saving(seeded, fake_yfinance):
    fake_yfinance["news"] = NEWS + [{"title": " "}, item("Board meets on Friday")]   # unusable, repeat
    at = fetch(run("home.py"))
    assert [m.value for m in at.metric] == ["4", "+0.15", "2 / 1 / 1"]
    scored = at.dataframe[0].value
    assert list(scored["title"]) == [n["content"]["title"] for n in NEWS]
    assert list(scored["label"]) == ["positive", "positive", "negative", "neutral"]
    assert list(scored["score"].round(2)) == [0.6, 0.6, -0.6, 0.0]
    assert set(scored["published_at"]) == {"2026-12-09T06:00:00+00:00"}
    assert len(at.dataframe[1].value) == 4          # stored history is still the seeded rows
    assert not at.success and not at.error and not at.warning
    assert len(storage.load_headlines(path=seeded)) == 7


def test_home_save_writes_to_the_temporary_database_only(seeded, fake_yfinance):
    fake_yfinance["news"] = NEWS
    at = run("home.py")
    at.checkbox[0].check()
    fetch(at)
    assert at.success[0].value == "Saved 4 new headline(s); 0 were already stored."
    saved = storage.load_headlines("RELIANCE.NS", seeded)
    assert len(saved) == 8
    assert set(saved.loc[saved["model"] == FINBERT_MODEL, "title"]) == {n["content"]["title"] for n in NEWS}
    assert at.caption[0].value == "8 headlines from 2026-12-01 to 2026-12-09 (IST dates)"
    assert len(at.dataframe[1].value) == 8          # the history cache was cleared after saving

    fetch(at)                                        # the box stays ticked; duplicates are skipped
    assert at.success[0].value == "Saved 0 new headline(s); 4 were already stored."
    assert len(storage.load_headlines(path=seeded)) == 11
    assert fake_yfinance["calls"] == 1              # the second click reuses the cached headlines


def test_home_changing_ticker_changes_history_and_what_is_saved(seeded, fake_yfinance):
    fake_yfinance["news"] = NEWS
    at = run("home.py")
    at.selectbox[0].select("TCS.NS").run()
    assert not at.exception
    assert at.subheader[0].value == "Stored history: TCS"
    assert list(at.dataframe[0].value["title"]) == ["TCS.NS note 3", "TCS.NS note 2", "TCS.NS note 1"]

    at.selectbox[0].select("WIPRO.NS").run()
    assert not at.exception
    assert at.subheader[0].value == "Stored history: WIPRO"
    assert "No stored headlines for this ticker yet." in at.info[0].value
    assert not at.dataframe and not at.get("vega_lite_chart")

    at.checkbox[0].check()
    fetch(at)
    assert at.success[0].value == "Saved 4 new headline(s); 0 were already stored."
    stored = storage.load_headlines(path=seeded)
    assert set(stored.loc[stored["model"] == FINBERT_MODEL, "ticker"]) == {"WIPRO.NS"}
    assert not at.info and len(at.dataframe[1].value) == 4


def test_home_warns_when_there_are_no_usable_headlines(seeded, fake_yfinance):
    fake_yfinance["news"] = [{"title": " "}, "not a dict"]
    at = run("home.py")
    at.checkbox[0].check()
    fetch(at)
    assert "returned no usable headlines" in at.warning[0].value
    assert not at.metric and not at.error and not at.success
    assert len(at.dataframe) == 1                   # only the stored history
    assert len(storage.load_headlines(path=seeded)) == 7


def test_home_reports_a_fetch_error_and_recovers(seeded, fake_yfinance):
    fake_yfinance["news"], fake_yfinance["errors"] = NEWS, 3     # one click uses up all three attempts
    at = fetch(run("home.py"))
    assert at.error[0].value == "Could not reach Yahoo Finance after retries: simulated outage"
    assert fake_yfinance["calls"] == 3
    assert not at.metric and not at.warning
    assert at.subheader[0].value == "Stored history: RELIANCE" and len(at.dataframe) == 1

    fetch(at)                                        # the failure is not cached
    assert not at.error
    assert at.metric[0].value == "4"


def test_backtest_shows_statistics_for_both_horizons(seeded, fake_yfinance):
    fake_yfinance["download"] = closes()
    at = run("backtest.py")
    assert at.title[0].value == "Backtest: sentiment vs. forward returns"
    assert "none of it is financial advice" in at.markdown[0].value
    assert fake_yfinance["symbols"] == ["RELIANCE.NS", "TCS.NS"]
    assert fake_yfinance["kwargs"]["start"] == "2026-11-24"     # a week before the first headline
    assert at.caption[0].value == "7 headlines · 2 tickers · 2026-12-01 to 2026-12-04"
    assert [m.label for m in at.metric] == ["Observations (stock-days)", "Pearson r", "Spearman ρ",
                                            "Hit rate", "Up-day rate (baseline)"]
    assert at.metric[0].value == "7"
    assert "n/a" not in [m.value for m in at.metric]
    assert "Only 7 observations with a known 1d forward return." in at.warning[0].value
    assert [s.value for s in at.subheader] == ["Daily score vs. forward return",
                                               "Per-stock correlation", "All statistics"]
    table = at.dataframe[0].value
    assert list(table["ticker"]) == ["ALL", "ALL", "RELIANCE.NS", "RELIANCE.NS", "TCS.NS", "TCS.NS"]
    assert list(table["n"]) == [7, 4, 4, 2, 3, 2]

    at.radio[0].set_value("5d").run()
    assert not at.exception
    assert at.metric[0].value == "4"
    assert "Only 4 observations with a known 5d forward return." in at.warning[0].value
    assert fake_yfinance["calls"] == 1              # prices come from the cache on the rerun


def test_backtest_without_headlines_asks_to_collect(fake_yfinance):
    at = run("backtest.py")
    assert "No stored headlines yet." in at.info[0].value
    assert not at.dataframe and not at.metric and not at.radio
    assert fake_yfinance["calls"] == 0


def test_backtest_without_forward_returns_shows_a_warning(seeded, fake_yfinance):
    fake_yfinance["download"] = closes(DAYS[:6])    # prices end on the first headline day
    at = run("backtest.py")
    assert [m.value for m in at.metric] == ["0", "n/a", "n/a", "n/a", "n/a"]
    assert "Only 0 observations" in at.warning[0].value
    assert [s.value for s in at.subheader] == ["All statistics"]
    assert set(at.dataframe[0].value["n"]) == {0}


def test_backtest_reports_a_price_download_error(seeded, fake_yfinance, monkeypatch):
    attempts = []

    def outage(*args, **kwargs):
        attempts.append(1)
        raise ConnectionError("simulated outage")

    monkeypatch.setattr(sys.modules["yfinance"], "download", outage)
    at = run("backtest.py")
    assert at.error[0].value == "Could not download prices: simulated outage"
    assert len(attempts) == 3
    assert not at.dataframe and not at.metric


def test_backtest_without_prices_shows_a_message(seeded, fake_yfinance):
    fake_yfinance["download"] = None                # Yahoo returned nothing
    at = run("backtest.py")
    assert at.error[0].value == "Could not download prices: Yahoo Finance returned no prices"
    assert not at.dataframe and not at.metric
    fake_yfinance["download"] = closes()            # the empty answer was not cached
    assert run("backtest.py").dataframe


def test_backtest_with_prices_that_end_before_the_headlines_shows_a_message(seeded, fake_yfinance):
    fake_yfinance["download"] = closes(DAYS[:3])    # last close is before the first headline
    at = run("backtest.py")
    assert "lines up with a downloaded price" in at.info[0].value
    assert not at.dataframe and not at.metric


def test_pages_do_not_import_the_model_stack(seeded, fake_yfinance, monkeypatch):
    for name in ("torch", "transformers"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    fake_yfinance["news"], fake_yfinance["download"] = NEWS, closes()
    at = run("home.py")
    at.checkbox[0].check()
    assert fetch(at).success
    assert run("backtest.py").dataframe
    assert "torch" not in sys.modules and "transformers" not in sys.modules
