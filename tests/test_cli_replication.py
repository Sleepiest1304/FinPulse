import json
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

from finpulse import cli, gdelt, replication as rp, storage
from tests.test_gdelt import gkg_line, zipped

NAMES = {"TCS.NS": "TCS", "INFY.NS": "Infosys", "WIPRO.NS": "Wipro",
         "CIPLA.NS": "Cipla", "NTPC.NS": "NTPC", "ONGC.NS": "ONGC"}
SURPRISE = [-9.0, -6.0, -1.0, 1.0, 6.0, 9.0]      # two tickers each in the bottom, middle and top tercile
TOP = ["NTPC.NS", "ONGC.NS"]
DAYS = pd.bdate_range("2025-12-15", periods=80)
EFFECT = 0.03
real_check_reference = rp.check_reference


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No model and no registered reference in these tests.

    Synthetic earnings cannot match the registered reference (228 releases), and
    ``build_sample`` raises when they differ, so ``check_reference`` is switched off
    here; test_replication.py tests the check itself. FinBERT must never be loaded:
    a title without a cached score fails the test instead.
    """
    def no_model(titles):
        raise AssertionError(f"FinBERT would be loaded for {titles}")

    monkeypatch.setattr(rp, "check_reference", lambda ref: None)
    monkeypatch.setattr(rp, "score_titles", no_model)


@pytest.fixture
def pulls(monkeypatch):
    calls = []

    def fake_pull(start, end, cache, **kwargs):
        calls.append((start, end, cache, kwargs))
        return {"done": 4, "skipped": 1, "bytes": 0, "indian": 0, "skipped_total": 2}

    monkeypatch.setattr(gdelt, "pull", fake_pull)
    return calls


def test_gdelt_pull_passes_options_and_prints_summary(pulls, tmp_path, capsys):
    assert cli.main(["gdelt-pull", "--cache", str(tmp_path / "c"), "--start", "20260301000000",
                     "--end", "20260301010000", "--workers", "2", "--pause", "0",
                     "--progress-every", "7"]) == 0
    assert pulls == [("20260301000000", "20260301010000", tmp_path / "c",
                      {"workers": 2, "pause": 0.0, "progress_every": 7})]
    assert "done: 4 files this run, 2 skipped in total (rerun to retry them)" in capsys.readouterr().out


def test_gdelt_pull_defaults_and_worker_limit(pulls, tmp_path, capsys):
    assert cli.main(["gdelt-pull", "--cache", str(tmp_path)]) == 0
    assert pulls == [("20260101000000", "20261124234500", tmp_path,
                      {"workers": 3, "pause": 0.5, "progress_every": 300})]
    with pytest.raises(SystemExit) as exc:
        cli.main(["gdelt-pull", "--cache", str(tmp_path), "--workers", "4"])     # at most 3 workers
    assert exc.value.code == 2 and len(pulls) == 1
    assert "invalid choice" in capsys.readouterr().err


def inputs(tmp_path, n_days=9, skipped=()):
    """Write replicate-h3 inputs; return the command line and the headline titles.

    Each of six companies has one negative headline on each of ``n_days`` event days,
    so the top and bottom terciles get 2 * n_days events each, and the top-tercile
    stocks gain EFFECT on every event day. The cache is written by ``gdelt.pull``
    with a stand-in fetch, one GKG file per event day; ``skipped`` timestamps 404.
    """
    event_days = DAYS[20::5][:n_days]
    rng = np.random.default_rng(0)
    ret = pd.DataFrame(rng.normal(0, 0.003, (len(DAYS), 7)), index=DAYS, columns=[*NAMES, "^NSEI"])
    ret.loc[event_days, TOP] += EFFECT
    (100 * (1 + ret).cumprod()).to_csv(tmp_path / "p.csv", index_label="date")
    pd.DataFrame({"earnings_date": "2026-01-02 05:00:00-05:00", "EPS Estimate": 1.0, "Reported EPS": 1.0,
                  "Surprise(%)": SURPRISE, "ticker": list(NAMES)}).to_csv(tmp_path / "e.csv", index=False)

    files, titles = {}, []
    for d in event_days:
        ts = f"{d:%Y%m%d}040000"                    # 09:30 IST, so the entry day is d
        day = [f"{name} shares slide on {d:%d %B}" for name in NAMES.values()]
        lines = [gkg_line(f"{ts}-{i}", "livemint.com", f"https://www.livemint.com/{ts}/{i}", t, ts)
                 for i, t in enumerate(day)]
        # Not headlines: a market story whose URL repeats every day, and a foreign outlet.
        lines.append(gkg_line(f"{ts}-6", "livemint.com", "https://www.livemint.com/r", "Rupee ends flat", ts))
        lines.append(gkg_line(f"{ts}-7", "reuters.com", "https://www.reuters.com/x", "Infosys wins deal", ts))
        files[ts] = "\n".join(lines)
        titles += day

    def fetch(url, timeout):
        ts = url.rsplit("/", 1)[-1][:14]
        if ts in skipped:
            raise HTTPError(url, 404, "Not Found", None, None)
        return zipped(files[ts])

    for ts in [*files, *skipped]:
        gdelt.pull(ts, ts, tmp_path / "cache", workers=1, pause=0, fetch=fetch, log=lambda m: None)
    pd.DataFrame({"title": titles, "score": -0.6}).to_csv(tmp_path / "s.csv", index=False)
    # The original database has one headline, on the first event day, for exploratory check E1.
    storage.save_scored([{"ticker": "NTPC.NS", "title": "NTPC plant outage", "publisher": None, "link": None,
                          "published_at": f"{event_days[0].date()}T04:00:00+00:00", "label": "negative",
                          "confidence": 0.9, "p_positive": 0.05, "p_negative": 0.9, "p_neutral": 0.05,
                          "score": -0.85}], "test", tmp_path / "orig.db")
    args = ["replicate-h3", "--cache", str(tmp_path / "cache"), "--prices", str(tmp_path / "p.csv"),
            "--earnings", str(tmp_path / "e.csv"), "--scores", str(tmp_path / "s.csv"),
            "--orig-db", str(tmp_path / "orig.db"), "--out", str(tmp_path / "out"), "--perm", "50"]
    return args, titles


def written(tmp_path):
    return {p.name for p in (tmp_path / "out").iterdir()}


def test_replicate_h3_without_run_reports_counts_only(tmp_path, capsys):
    args, _ = inputs(tmp_path, skipped=["20260401000000"])       # an incomplete pull is reported, not hidden
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert '"top_tercile": 18' in out and "Counts only. H3 has not been run" in out
    assert written(tmp_path) == {"v3_replication_counts.json"}   # no verdict file
    counts = json.loads((tmp_path / "out" / "v3_replication_counts.json").read_text())
    expected = {"files_in_manifest": 10, "files_read": 9, "files_skipped": 1, "files_retried": 0,
                "gkg_records": 72, "indian_outlet_records": 63, "indian_outlet_records_after_url_dedup": 55,
                "ticker_headline_rows": 54, "distinct_headlines": 54, "stock_day_events": 54,
                "negative_events": 54, "top_tercile": 18, "bottom_tercile": 18, "tickers": 6,
                "first_event": "2026-01-12", "sufficient": True}
    assert {k: counts[k] for k in expected} == expected


def test_replicate_h3_can_drop_holiday_rows(tmp_path, monkeypatch):
    args, _ = inputs(tmp_path)
    prices = pd.read_csv(tmp_path / "p.csv", parse_dates=["date"]).set_index("date")
    prices.iloc[5] = prices.iloc[4]                          # a holiday repeat ...
    prices.iloc[5, -1] = float("nan")                        # ... with no index value
    prices.to_csv(tmp_path / "p.csv", index_label="date")
    build_sample, used = rp.build_sample, []
    monkeypatch.setattr(rp, "build_sample",
                        lambda heads, px, earn: used.append(list(px.index)) or build_sample(heads, px, earn))
    assert cli.main(args) == 0
    assert used[-1] == list(DAYS)                            # as registered: every row
    assert cli.main(args + ["--sessions-only"]) == 0
    assert used[-1] == [*DAYS[:5], *DAYS[6:]]


def test_replicate_h3_run_writes_the_verdict_without_headline_text(tmp_path, capsys):
    args, titles = inputs(tmp_path)
    assert cli.main(args + ["--run"]) == 0
    assert written(tmp_path) == {"v3_replication.json", "v3_replication_counts.json",
                                 "v3_replication_exploratory.csv"}
    text = {name: (tmp_path / "out" / name).read_text() for name in written(tmp_path)}
    result = json.loads(text["v3_replication.json"])
    assert set(result) == {"h3", "exploratory", "counts"}
    assert result["counts"] == json.loads(text["v3_replication_counts.json"])
    h3 = result["h3"]
    assert h3["n"] == 36 and h3["estimate"] == pytest.approx(EFFECT, abs=0.005)
    assert h3["verdict"] == "replicated" and h3["p_one_sided"] < 0.05
    assert [(r["id"], r["n"]) for r in result["exploratory"]] == [("E1", 35), ("E2", 36), ("E3", 36)]
    expl = pd.read_csv(tmp_path / "out" / "v3_replication_exploratory.csv")
    assert expl["id"].tolist() == ["E1", "E2", "E3"]
    for body in text.values():
        assert not any(t in body for t in titles + ["Rupee ends flat", "NTPC plant outage"])
    assert "VERDICT: replicated" in capsys.readouterr().out


def test_replicate_h3_refuses_a_second_run(tmp_path, capsys):
    args, _ = inputs(tmp_path)
    assert cli.main(args + ["--run"]) == 0
    first = {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir()}
    capsys.readouterr()
    (tmp_path / "s.csv").unlink()                                  # refused before anything is scored
    assert cli.main(args + ["--run", "--perm", "60"]) == 2        # a rerun would change p_perm
    out = capsys.readouterr().out
    assert "the registered test has already been run once" in out and "VERDICT" not in out
    assert {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir()} == first


def test_replicate_h3_stops_when_the_cache_has_no_headlines(tmp_path, capsys):
    args, _ = inputs(tmp_path)
    args[args.index("--cache") + 1] = str(tmp_path / "empty")
    assert cli.main(args) == 1
    assert "run gdelt-pull first" in capsys.readouterr().out and not (tmp_path / "out").exists()


def test_replicate_h3_is_not_run_when_a_group_is_too_small(tmp_path, capsys):
    args, _ = inputs(tmp_path, n_days=7)                          # 14 events per group, one short
    assert cli.main(args + ["--run"]) == 0
    out = capsys.readouterr().out
    assert '"sufficient": false' in out and "VERDICT: underpowered, not tested" in out
    assert written(tmp_path) == {"v3_replication_counts.json"}


@pytest.mark.parametrize("cached", [0, 5])
def test_replicate_h3_scores_only_uncached_titles_and_saves_them(cached, tmp_path, monkeypatch, capsys):
    args, titles = inputs(tmp_path, n_days=2)
    scores = tmp_path / "s.csv"
    if cached:
        pd.read_csv(scores).iloc[:cached].to_csv(scores, index=False)
    else:
        scores.unlink()                                           # no score cache yet
    asked = []

    def scorer(missing):
        asked.extend(missing)
        return pd.DataFrame({"title": missing, "score": -0.5})

    monkeypatch.setattr(rp, "score_titles", scorer)
    assert cli.main(args) == 0
    assert asked == sorted(titles[cached:])
    assert f"scoring {12 - cached} new titles with FinBERT" in capsys.readouterr().out
    assert sorted(pd.read_csv(scores)["title"]) == sorted(titles)


def test_replicate_h3_stops_on_an_unregistered_surprise_reference(tmp_path, monkeypatch):
    args, _ = inputs(tmp_path)
    monkeypatch.setattr(rp, "check_reference", real_check_reference)
    with pytest.raises(ValueError, match="differs from the registered"):
        cli.main(args + ["--run"])
    assert not (tmp_path / "out").exists()
