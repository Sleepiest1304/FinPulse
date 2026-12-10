import json

import pandas as pd
import pytest

from finpulse import cli, storage


def test_collect_rejects_unknown_ticker(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["collect", "AAPL"])
    assert exc.value.code == 2
    assert "Unknown Nifty 50 ticker" in capsys.readouterr().err


def test_requires_a_command():
    with pytest.raises(SystemExit):
        cli.main([])


def test_collect_exit_code_reflects_total_failure(monkeypatch, tmp_path):
    calls = {}

    def fake_collect(tickers, db, pause):
        calls["tickers"] = tickers
        return {"fetched": 0, "new": 0, "failed": list(tickers)}

    monkeypatch.setattr("finpulse.collect.collect", fake_collect)
    assert cli.main(["collect", "tcs", "INFY", "--db", str(tmp_path / "t.db")]) == 1
    assert calls["tickers"] == ["TCS.NS", "INFY.NS"]


@pytest.mark.parametrize("summary, code", [
    ({"fetched": 0, "new": 0, "failed": []}, 1),             # Yahoo answered with nothing at all
    ({"fetched": 9, "new": 0, "failed": ["INFY.NS"]}, 0),    # one ticker down, the rest collected
])
def test_collect_fails_only_when_nothing_was_fetched(summary, code, monkeypatch, tmp_path):
    monkeypatch.setattr("finpulse.collect.collect", lambda tickers, db, pause: summary)
    assert cli.main(["collect", "TCS", "INFY", "--db", str(tmp_path / "t.db")]) == code


def test_backtest_with_empty_db_returns_1(tmp_path, capsys):
    assert cli.main(["backtest", "--db", str(tmp_path / "t.db"), "--out", str(tmp_path)]) == 1
    assert "No headlines stored yet" in capsys.readouterr().out


def test_backtest_writes_results(monkeypatch, tmp_path):
    db = tmp_path / "t.db"
    storage.save_scored([{"ticker": "TCS.NS", "title": "a", "publisher": None, "link": None,
                          "published_at": "2026-11-02T04:00:00+00:00", "label": "positive",
                          "confidence": 0.9, "p_positive": 0.9, "p_negative": 0.0,
                          "p_neutral": 0.1, "score": 0.9}], "m", db)
    days = pd.to_datetime(["2026-11-02", "2026-11-03"])
    monkeypatch.setattr("finpulse.prices.fetch_prices",
                        lambda tickers, start: pd.DataFrame({"TCS.NS": [100.0, 101.0]}, index=days))
    assert cli.main(["backtest", "--db", str(db), "--out", str(tmp_path)]) == 0
    panel = pd.read_csv(tmp_path / "backtest_panel.csv")
    assert panel.loc[0, "ret_1d"] == pytest.approx(0.01)
    assert (tmp_path / "backtest_summary.csv").exists()

    # Yahoo returns nothing: the earlier results are left alone.
    before = (tmp_path / "backtest_summary.csv").read_bytes()
    monkeypatch.setattr("finpulse.prices.fetch_prices", lambda tickers, start: pd.DataFrame())
    assert cli.main(["backtest", "--db", str(db), "--out", str(tmp_path)]) == 1
    assert (tmp_path / "backtest_summary.csv").read_bytes() == before


def test_evaluate_writes_json_and_markdown(monkeypatch, tmp_path):
    monkeypatch.setattr("finpulse.evaluation.load_phrasebank",
                        lambda subset: (["good", "bad"], ["positive", "negative"]))
    assert cli.main(["evaluate", "--subsets", "allagree", "--models", "majority",
                     "--out", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "model_eval.json").read_text())
    assert data["results"][0]["n"] == 2
    assert "in-sample" in data["caveat"]
    assert (tmp_path / "model_eval.md").read_text().startswith("| Subset |")


def test_eventstudy_writes_summaries(tmp_path):
    db = tmp_path / "t.db"
    days = pd.bdate_range("2026-01-05", periods=30)
    words = ["orders", "hiring", "deal", "outage", "margin", "visa", "cloud", "layoffs", "bonus", "office"]
    rows = [{"ticker": "TCS.NS", "title": f"TCS {words[i // 2]} update {i}",
             "publisher": None, "link": None,
             "published_at": f"{days[i].date()}T04:00:00+00:00", "label": "negative",
             "confidence": 0.9, "p_positive": 0.05, "p_negative": 0.9, "p_neutral": 0.05,
             "score": -0.85} for i in range(0, 20, 2)]
    storage.save_scored(rows, model="test", path=db)
    prices = pd.DataFrame({"date": days, "TCS.NS": range(100, 130), "^NSEI": range(200, 230)})
    prices.to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame({"earnings_date": ["2026-01-02 05:00:00-05:00"], "EPS Estimate": [1.0],
                  "Reported EPS": [1.1], "Surprise(%)": [10.0], "ticker": ["TCS.NS"]}
                 ).to_csv(tmp_path / "e.csv", index=False)
    code = cli.main(["eventstudy", "--db", str(db), "--prices", str(tmp_path / "p.csv"),
                     "--earnings", str(tmp_path / "e.csv"), "--out", str(tmp_path), "--perm", "20"])
    assert code == 0
    conf = pd.read_csv(tmp_path / "v3_confirmatory.csv")
    assert conf["id"].tolist() == ["H1", "H2", "H3", "H4"]
    counts = json.loads((tmp_path / "v3_counts.json").read_text())
    assert counts["headlines"] == 10 and counts["negative_events"] == 10
    assert (tmp_path / "v3_exploratory.csv").exists() and (tmp_path / "v3_robustness.csv").exists()


@pytest.mark.filterwarnings("ignore:All-NaN slice")     # one event: nothing to winsorise
def test_eventstudy_can_drop_rows_that_are_not_closes(tmp_path, monkeypatch):
    import finpulse.eventstudy as es

    db = tmp_path / "t.db"
    days = pd.bdate_range("2026-01-05", periods=12)
    storage.save_scored([{"ticker": "TCS.NS", "title": "TCS outage", "publisher": None, "link": None,
                          "published_at": f"{days[1].date()}T04:00:00+00:00", "label": "negative",
                          "confidence": 0.9, "p_positive": 0.05, "p_negative": 0.9, "p_neutral": 0.05,
                          "score": -0.85}], model="test", path=db)
    prices = pd.DataFrame({"date": days, "TCS.NS": range(100, 112), "INFY.NS": range(50, 62),
                           "^NSEI": [float(v) for v in range(200, 212)]})
    prices.loc[5, ["TCS.NS", "INFY.NS", "^NSEI"]] = [104, 54, float("nan")]      # a holiday repeat
    prices.to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame({"earnings_date": ["2026-01-02 05:00:00-05:00"], "EPS Estimate": [1.0],
                  "Reported EPS": [1.1], "Surprise(%)": [10.0], "ticker": ["TCS.NS"]}
                 ).to_csv(tmp_path / "e.csv", index=False)
    build, used = es.build, []
    monkeypatch.setattr(es, "build", lambda heads, px, earn: used.append(list(px.index)) or build(heads, px, earn))

    def price_days(*flags):
        assert cli.main(["eventstudy", "--db", str(db), "--prices", str(tmp_path / "p.csv"), "--earnings",
                         str(tmp_path / "e.csv"), "--out", str(tmp_path / "out"), "--perm", "20", *flags]) == 0
        return used[-1]

    assert price_days() == list(days)                                   # as registered: every row
    assert price_days("--sessions-only") == [*days[:5], *days[6:]]
    assert price_days("--sessions-only", "--last-close", str(days[9].date())) == [*days[:5], *days[6:10]]



def test_fetch_v3_data_refuses_out_inside_repo(fake_yfinance, capsys):
    assert cli.main(["fetch-v3-data", "--out", str(cli.ROOT / "results" / "v3data")]) == 2
    assert "inside the repository" in capsys.readouterr().out
    assert fake_yfinance["calls"] == 0 and not (cli.ROOT / "results" / "v3data").exists()


def test_fetch_v3_data_writes_files_eventstudy_can_load(fake_yfinance, yahoo_earnings, monkeypatch,
                                                        tmp_path, capsys):
    from finpulse.eventstudy import prepare_earnings

    monkeypatch.setattr(cli, "NIFTY50", ["TCS.NS", "INFY.NS", "WIPRO.NS"])
    days = pd.DatetimeIndex(pd.bdate_range("2026-10-08", periods=3), name="Date")
    cols = pd.MultiIndex.from_product([["Close"], ["INFY.NS", "TCS.NS", "WIPRO.NS", "^NSEI"]])
    nan = float("nan")
    fake_yfinance["download"] = pd.DataFrame([[1.5, 10.0, nan, 100.0], [2.5, 11.0, nan, 101.0],
                                              [3.5, 12.0, nan, 102.0]], index=days, columns=cols)
    fake_yfinance["earnings"] = {"TCS.NS": yahoo_earnings, "INFY.NS": ConnectionError("simulated outage")}
    out = tmp_path / "v3"
    assert cli.main(["fetch-v3-data", "--out", str(out), "--pause", "0", "--end", "2026-11-26"]) == 0
    assert fake_yfinance["symbols"] == ["TCS.NS", "INFY.NS", "WIPRO.NS", "^NSEI"]
    assert (fake_yfinance["kwargs"]["start"], fake_yfinance["kwargs"]["end"]) == ("2025-11-01", "2026-11-26")

    prices = pd.read_csv(out / "prices_v3.csv", parse_dates=["date"]).set_index("date")
    assert list(prices.columns) == ["INFY.NS", "TCS.NS", "^NSEI"]       # WIPRO.NS came back empty
    assert prices.index.equals(pd.DatetimeIndex(days, name="date")) and prices.loc[days[2], "^NSEI"] == 102.0
    earnings = prepare_earnings(pd.read_csv(out / "earnings_v3.csv"), prices.index)
    assert earnings["ticker"].tolist() == ["TCS.NS"] * 2
    assert earnings.loc[0, "available"] == days[2] and earnings.loc[0, "surprise"] == pytest.approx(2.27)

    printed = capsys.readouterr().out
    assert "prices: 2 tickers + ^NSEI, 3 days; earnings: 1 tickers, 2 rows" in printed
    assert "failed: prices ['WIPRO.NS'], earnings ['INFY.NS', 'WIPRO.NS']" in printed
    assert "2026-11-25" in printed and "will not reproduce" in printed


def test_fetch_v3_data_writes_nothing_without_the_index(fake_yfinance, yahoo_earnings, monkeypatch,
                                                        tmp_path, capsys):
    monkeypatch.setattr(cli, "NIFTY50", ["TCS.NS"])
    fake_yfinance["download"] = pd.DataFrame()
    fake_yfinance["earnings"] = {"TCS.NS": yahoo_earnings}
    assert cli.main(["fetch-v3-data", "--out", str(tmp_path / "v3"), "--pause", "0"]) == 1
    assert "nothing written" in capsys.readouterr().out and not (tmp_path / "v3").exists()
