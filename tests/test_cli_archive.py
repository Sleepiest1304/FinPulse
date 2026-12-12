import csv
import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from finpulse import archive, cli, gdelt, storage
from finpulse.config import ROOT
from tests.test_archive import headline, query, write_records

COMMANDS = ["archive-import", "archive-score", "archive-status"]


@pytest.mark.parametrize("command", COMMANDS + ["archive-gdelt"])
def test_archive_commands_need_a_path(command, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "ARCHIVE_PATH", None)
    extra = ["--cache", str(tmp_path / "cache")] if command == "archive-gdelt" else []
    assert cli.main([command, *extra]) == 2
    assert "FINPULSE_ARCHIVE" in capsys.readouterr().out


@pytest.mark.parametrize("command", COMMANDS + ["archive-gdelt"])
def test_archive_inside_the_repository_is_refused(command, tmp_path, capsys):
    inside = ROOT / "data" / "never_created.db"
    extra = ["--cache", str(tmp_path / "cache")] if command == "archive-gdelt" else []
    assert cli.main([command, "--archive", str(inside), *extra]) == 2
    assert "outside the repository" in capsys.readouterr().out
    assert not inside.exists()


def test_archive_path_can_come_from_the_environment_default(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "ARCHIVE_PATH", tmp_path / "a.db")
    assert cli.main(["archive-status"]) == 1
    assert "No archive at" in capsys.readouterr().out


def test_archive_import(tmp_path, capsys):
    db, a = tmp_path / "t.db", tmp_path / "a.db"
    assert cli.main(["archive-import", "--archive", str(a), "--db", str(db)]) == 1
    assert "No headline database" in capsys.readouterr().out and not db.exists()

    storage.save_scored([headline("a"), headline("b")], "m", db)
    assert cli.main(["archive-import", "--archive", str(a), "--db", str(db)]) == 0
    assert "2 captures and 2 scores added from t.db" in capsys.readouterr().out
    assert cli.main(["archive-import", "--archive", str(a), "--db", str(db)]) == 0
    assert "0 captures and 0 scores added" in capsys.readouterr().out
    assert query(a, "SELECT command, captures_added, scores_added, note FROM runs ORDER BY rowid") == [
        ("archive-import", 2, 2, "from t.db"), ("archive-import", 0, 0, "from t.db")]


@pytest.mark.parametrize("start, end, last, expected", [
    (None, None, None, ("20261211103000", "20261212101500")),                  # first run: one day back
    (None, None, "20261212060000", ("20261212061500", "20261212101500")),      # carry on after the last run
    ("20261201000000", None, "20261212060000", ("20261201000000", "20261212101500")),
    (None, "20261212080000", "20261212060000", ("20261212061500", "20261212080000")),
    (None, None, "20261212101500", ("20261212103000", "20261212101500")),      # nothing new: start > end
])
def test_gdelt_window(start, end, last, expected):
    now = datetime(2026, 12, 12, 10, 37, 12)        # the newest file likely posted is the 10:15 one
    assert cli.gdelt_window(start, end, last, now) == expected


@pytest.fixture
def fake_pull(monkeypatch):
    """Stand-in for ``gdelt.pull``. Every file has one Wipro headline, except those in ``missing``,
    which GDELT does not have; the manifest and record files are written as the real pull writes them."""
    state = {"calls": [], "missing": set()}

    def pull(start, end, cache, workers=3, pause=0.5, **kwargs):
        state["calls"].append((start, end))
        cache.mkdir(parents=True, exist_ok=True)
        new = not (cache / "manifest.csv").exists()
        with open(cache / "manifest.csv", "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=gdelt.MANIFEST_COLS, restval="")
            if new:
                w.writeheader()
            for ts in gdelt.gkg_timestamps(start, end):
                if ts in state["missing"]:
                    w.writerow({"file": ts, "status": "skipped"})
                    continue
                write_records(cache, ts, [
                    [f"{ts}-1", ts, "livemint.com", f"https://m/{ts}", f"Wipro wins order {ts}"],
                    [f"{ts}-2", ts, "thehindu.com", "https://h/2", "Rupee ends flat"]])
                w.writerow({"file": ts, "status": "ok"})
        return {}

    monkeypatch.setattr("finpulse.gdelt.pull", pull)
    return state


def gdelt_args(tmp_path, *extra):
    return ["archive-gdelt", "--archive", str(tmp_path / "a.db"), "--cache", str(tmp_path / "cache"), *extra]


RUNS = "SELECT window_start, window_end, captures_added, note FROM runs ORDER BY rowid"


def test_archive_gdelt_adds_named_headlines_and_carries_on(tmp_path, fake_pull, capsys):
    a = tmp_path / "a.db"
    assert cli.main(gdelt_args(tmp_path, "--start", "20261212000000", "--end", "20261212001500")) == 0
    assert "2 headlines name a Nifty 50 company, 2 new; 0 files skipped" in capsys.readouterr().out
    assert query(a, "SELECT source, ticker, publisher, source_seen_at, origin FROM captures") == [
        ("gdelt", "WIPRO.NS", "livemint.com", "2026-12-12T00:00:00+00:00", "live"),
        ("gdelt", "WIPRO.NS", "livemint.com", "2026-12-12T00:15:00+00:00", "live")]

    assert cli.main(gdelt_args(tmp_path, "--end", "20261212010000")) == 0       # no --start this time
    assert fake_pull["calls"][-1] == ("20261212003000", "20261212010000")
    assert query(a, RUNS) == [("20261212000000", "20261212001500", 2, "0 files skipped"),
                              ("20261212003000", "20261212010000", 3, "0 files skipped")]

    assert cli.main(gdelt_args(tmp_path, "--end", "20261212010000")) == 0       # already covered
    assert "Nothing to fetch" in capsys.readouterr().out and len(fake_pull["calls"]) == 2


def test_archive_gdelt_waits_for_files_not_posted_yet(tmp_path, fake_pull, capsys):
    a = tmp_path / "a.db"
    fake_pull["missing"] = {"20261212003000", "20261212004500"}                 # the two newest
    assert cli.main(gdelt_args(tmp_path, "--start", "20261212000000", "--end", "20261212004500")) == 0
    out = capsys.readouterr().out
    assert "20261212000000 to 20261212001500" in out and "0 files skipped" in out
    assert "Files after 20261212001500 are not posted yet" in out and "Rerun" not in out
    assert query(a, RUNS) == [("20261212000000", "20261212001500", 2, "0 files skipped")]

    fake_pull["missing"] = set()                                                # posted by the next run
    assert cli.main(gdelt_args(tmp_path, "--end", "20261212004500")) == 0
    assert fake_pull["calls"][-1] == ("20261212003000", "20261212004500")
    assert query(a, "SELECT COUNT(*) FROM captures") == [(4,)]


def test_archive_gdelt_reports_a_gap_and_how_to_retry_it(tmp_path, fake_pull, capsys):
    fake_pull["missing"] = {"20261212001500"}                                   # one file in the middle
    assert cli.main(gdelt_args(tmp_path, "--start", "20261212000000", "--end", "20261212003000")) == 0
    out = capsys.readouterr().out
    assert "2 new; 1 files skipped" in out
    assert "Rerun with --start 20261212000000 --end 20261212003000" in out
    assert query(tmp_path / "a.db", RUNS) == [("20261212000000", "20261212003000", 2, "1 files skipped")]


def test_archive_gdelt_records_nothing_when_no_file_is_available(tmp_path, fake_pull, capsys):
    fake_pull["missing"] = {"20261212000000", "20261212001500"}
    assert cli.main(gdelt_args(tmp_path, "--start", "20261212000000", "--end", "20261212001500")) == 0
    assert "nothing recorded" in capsys.readouterr().out
    assert query(tmp_path / "a.db", "SELECT COUNT(*) FROM runs") == [(0,)]


def test_archive_gdelt_refuses_a_cache_inside_the_repository(tmp_path, fake_pull, capsys):
    assert cli.main(["archive-gdelt", "--archive", str(tmp_path / "a.db"),
                     "--cache", str(ROOT / "data" / "gdelt")]) == 2
    assert "inside the repository" in capsys.readouterr().out and not fake_pull["calls"]


def test_archive_score_scores_each_capture_once_per_revision(tmp_path, monkeypatch, capsys):
    a = tmp_path / "a.db"
    run = archive.start_run("test")
    archive.add_captures([{"ticker": "TCS.NS", "title": "up"}, {"ticker": "INFY.NS", "title": "down"}],
                         "gdelt", run, a)
    result = {"label": "neutral", "confidence": 0.8, "p_positive": 0.1, "p_negative": 0.1, "p_neutral": 0.8}
    monkeypatch.setattr("finpulse.sentiment.get_sentiment",
                        lambda titles: [{**result, "score": 0.25 * len(t)} for t in titles])
    revision = {"value": "rev1"}
    monkeypatch.setattr("finpulse.sentiment.model_revision", lambda: revision["value"])

    assert cli.main(["archive-score", "--archive", str(a)]) == 0
    assert "2 scores added (ProsusAI/finbert, revision rev1)" in capsys.readouterr().out
    assert cli.main(["archive-score", "--archive", str(a)]) == 0
    assert "Nothing to score" in capsys.readouterr().out
    revision["value"] = "rev2"
    assert cli.main(["archive-score", "--archive", str(a)]) == 0
    assert query(a, "SELECT capture_id, model_revision, score FROM scores ORDER BY id") == [
        (1, "rev1", 0.5), (2, "rev1", 1.0), (1, "rev2", 0.5), (2, "rev2", 1.0)]


def test_archive_status_reports_counts_and_fails_on_an_edited_row(tmp_path, capsys):
    db, a = tmp_path / "t.db", tmp_path / "a.db"
    storage.save_scored([headline("a"), headline("b", ticker="INFY.NS")], "m", db)
    cli.main(["archive-import", "--archive", str(a), "--db", str(db)])
    capsys.readouterr()

    assert cli.main(["archive-status", "--archive", str(a)]) == 0
    out = capsys.readouterr().out
    assert "yahoo: 2 captures, 2 tickers" in out and "m (revision unknown): 2 scores" in out
    assert "1 runs recorded" in out and f"digest: {archive.digest(a)}" in out

    with closing(sqlite3.connect(a)) as conn, conn:
        conn.execute("DROP TRIGGER captures_no_update")
        conn.execute("UPDATE captures SET title = 'rewritten' WHERE id = 1")
    assert cli.main(["archive-status", "--archive", str(a)]) == 1
    out = capsys.readouterr().out
    assert "HASH CHECK FAILED: captures [1], scores []" in out and "digest:" not in out
