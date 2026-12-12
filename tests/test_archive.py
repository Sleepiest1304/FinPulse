import csv
import gzip
import sqlite3
from contextlib import closing

import pytest

from finpulse import archive, storage
from finpulse.gdelt import RECORD_COLS


def cap(title, ticker="TCS.NS", **extra):
    return {"ticker": ticker, "title": title, "publisher": "P", "link": f"https://x/{title}", **extra}


def scored(capture_id, score=0.5, **extra):
    return {"capture_id": capture_id, "label": "positive", "confidence": 0.9, "p_positive": 0.7,
            "p_negative": 0.2, "p_neutral": 0.1, "score": score, **extra}


def query(path, sql):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(sql).fetchall()


@pytest.fixture
def run():
    return archive.start_run("test")


@pytest.fixture
def clock(monkeypatch):
    """Set the archive's clock: ``clock("2026-12-12T10:00:00+00:00")``."""
    return lambda stamp: monkeypatch.setattr(archive, "_now", lambda: stamp)


def test_capture_is_stored_once_and_keeps_its_first_seen_time(tmp_path, run, clock):
    a = tmp_path / "a.db"
    clock("2026-12-12T10:00:00+00:00")
    assert archive.add_captures([cap("x")], "yahoo", run, a) == 1
    clock("2026-12-13T10:00:00+00:00")
    assert archive.add_captures([cap("x", publisher="changed"), cap("y")], "yahoo", run, a) == 1
    assert query(a, "SELECT title, publisher, first_seen_at, origin FROM captures ORDER BY id") == [
        ("x", "P", "2026-12-12T10:00:00+00:00", "live"),
        ("y", "P", "2026-12-13T10:00:00+00:00", "live")]


def test_another_source_or_ticker_is_a_separate_capture(tmp_path, run):
    a = tmp_path / "a.db"
    archive.add_captures([cap("x"), cap("x", ticker="INFY.NS")], "yahoo", run, a)
    assert archive.add_captures([cap("x")], "gdelt", run, a) == 1
    assert query(a, "SELECT COUNT(*) FROM captures") == [(3,)]


def test_rows_without_a_ticker_or_title_are_skipped(tmp_path, run):
    rows = [{"ticker": "TCS.NS", "title": "  "}, {"ticker": None, "title": "a"},
            {"ticker": "TCS.NS", "title": float("nan")}]
    assert archive.add_captures(rows, "yahoo", run, tmp_path / "a.db") == 0


def test_missing_fields_are_stored_as_null(tmp_path, run):
    a = tmp_path / "a.db"
    archive.add_captures([{"ticker": "TCS.NS", "title": "x", "publisher": float("nan"), "link": ""}],
                         "yahoo", run, a)
    assert query(a, "SELECT publisher, link, published_at, source_seen_at FROM captures") == [
        (None, None, None, None)]


@pytest.mark.parametrize("sql", [
    "UPDATE captures SET title = 'z'",
    "DELETE FROM captures",
    "INSERT OR REPLACE INTO captures (source, ticker, title, first_seen_at, origin, run_id, record_hash) "
    "VALUES ('yahoo', 'TCS.NS', 'x', 't', 'live', 'r', 'h')",
    "UPDATE scores SET score = 0",
    "DELETE FROM scores",
    "UPDATE runs SET note = 'edited'",
    "DELETE FROM runs",
])
def test_rows_cannot_be_changed_or_deleted(tmp_path, run, sql):
    a = tmp_path / "a.db"
    archive.add_captures([cap("x")], "yahoo", run, a)
    archive.add_scores([scored(1)], "m", "r1", run, a)
    archive.finish_run(run, a, 1, 1)
    before = archive.digest(a)
    with closing(archive.connect(a)) as conn, pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute(sql)
    assert archive.digest(a) == before
    assert query(a, "SELECT COUNT(*) FROM captures") == [(1,)]


def test_each_model_revision_scores_a_capture_once(tmp_path, run):
    a = tmp_path / "a.db"
    archive.add_captures([cap("x"), cap("y")], "yahoo", run, a)
    assert archive.unscored("m", "r1", a) == [(1, "x"), (2, "y")]
    assert archive.add_scores([scored(1, 0.5)], "m", "r1", run, a) == 1
    assert archive.add_scores([scored(1, -0.9)], "m", "r1", run, a) == 0     # the first score stands
    assert archive.unscored("m", "r1", a) == [(2, "y")]
    assert archive.add_scores([scored(1, 0.4)], "m", "r2", run, a) == 1      # new weights: a new row
    assert query(a, "SELECT model_revision, score FROM scores ORDER BY id") == [("r1", 0.5), ("r2", 0.4)]
    assert archive.unscored("other", "r1", a) == [(1, "x"), (2, "y")]


def test_a_score_that_is_not_a_number_is_refused(tmp_path, run):
    a = tmp_path / "a.db"
    archive.add_captures([cap("x")], "yahoo", run, a)
    with pytest.raises(ValueError):
        archive.add_scores([scored(1, float("nan"))], "m", "r1", run, a)


def test_verify_finds_a_row_edited_behind_the_triggers(tmp_path, run):
    a = tmp_path / "a.db"
    archive.add_captures([cap("x"), cap("y")], "yahoo", run, a)
    archive.add_scores([scored(1), scored(2)], "m", "r1", run, a)
    assert archive.verify(a) == {"captures": [], "scores": []}
    with closing(sqlite3.connect(a)) as conn, conn:
        conn.execute("DROP TRIGGER captures_no_update")
        conn.execute("DROP TRIGGER scores_no_update")
        conn.execute("UPDATE captures SET title = 'rewritten' WHERE id = 2")
        conn.execute("UPDATE scores SET score = 0.99 WHERE id = 1")
    assert archive.verify(a) == {"captures": [2], "scores": [1]}


def test_digest_changes_only_when_a_row_is_added(tmp_path, run):
    a = tmp_path / "a.db"
    archive.add_captures([cap("x")], "yahoo", run, a)
    first = archive.digest(a)
    assert archive.digest(a) == first and len(first) == 64
    archive.add_captures([cap("x")], "yahoo", run, a)                        # a duplicate adds nothing
    assert archive.digest(a) == first
    archive.add_scores([scored(1)], "m", "r1", run, a)
    second = archive.digest(a)
    archive.add_captures([cap("y")], "yahoo", run, a)
    assert len({first, second, archive.digest(a)}) == 3


def headline(title, ticker="TCS.NS", publisher="P"):
    return {"ticker": ticker, "title": title, "publisher": publisher, "link": None,
            "published_at": "2026-11-02T04:00:00+00:00", "label": "positive", "confidence": 0.9,
            "p_positive": 0.7, "p_negative": 0.2, "p_neutral": 0.1, "score": 0.5}


def test_import_copies_the_headline_database_once(tmp_path, run):
    db, a = tmp_path / "t.db", tmp_path / "a.db"
    storage.save_scored([headline("a"), headline("b", publisher=None)], "ProsusAI/finbert", db)
    assert archive.import_headlines(db, a, run) == (2, 2)
    assert archive.import_headlines(db, a, run) == (0, 0)

    fetched = dict(query(db, "SELECT title, fetched_at FROM headlines"))
    rows = query(a, "SELECT c.title, c.source, c.origin, c.first_seen_at, c.published_at, s.model, "
                    "s.model_revision, s.scored_at, s.score FROM captures c JOIN scores s "
                    "ON s.capture_id = c.id ORDER BY c.id")
    assert rows == [(t, "yahoo", "import:t.db", fetched[t], "2026-11-02T04:00:00+00:00",
                     "ProsusAI/finbert", "unknown", fetched[t], 0.5) for t in ("a", "b")]

    storage.save_scored([headline("c")], "ProsusAI/finbert", db)
    assert archive.import_headlines(db, a, run) == (1, 1)
    assert archive.verify(a) == {"captures": [], "scores": []}


def write_records(cache, ts, records):
    (cache / "records").mkdir(parents=True, exist_ok=True)
    with gzip.open(cache / "records" / f"{ts}.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(RECORD_COLS)
        w.writerows(records)


def test_gdelt_rows_gives_one_row_per_company_named(tmp_path):
    write_records(tmp_path, "20261015073000", [
        ["20261015073000-1", "20261015073000", "livemint.com", "https://m/1", "TCS, Infosys gain"],
        ["20261015073000-2", "20261015073000", "thehindu.com", "https://h/2", "Rupee ends flat"]])
    rows = archive.gdelt_rows(tmp_path, ["20261015071500", "20261015073000"])   # the first file is absent
    assert rows == [{"ticker": t, "title": "TCS, Infosys gain", "publisher": "livemint.com",
                     "link": "https://m/1", "source_seen_at": "2026-10-15T07:30:00+00:00"}
                    for t in ("INFY.NS", "TCS.NS")]


def test_runs_record_what_was_added_and_the_window(tmp_path, run, monkeypatch):
    a = tmp_path / "a.db"
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    assert archive.last_window_end("archive-gdelt", a) is None
    archive.finish_run(archive.start_run("archive-gdelt"), a, captures_added=4,
                       window=("20261212000000", "20261212234500"), note="0 files skipped")
    archive.finish_run(archive.start_run("archive-gdelt"), a, window=("20261201000000", "20261201234500"))
    archive.finish_run(run, a, scores_added=2)
    assert archive.last_window_end("archive-gdelt", a) == "20261212234500"
    assert query(a, "SELECT command, code_version, captures_added, scores_added, window_start, note "
                    "FROM runs ORDER BY rowid")[0] == (
        "archive-gdelt", "abc123", 4, 0, "20261212000000", "0 files skipped")


def test_code_version_falls_back_when_git_is_unavailable(monkeypatch):
    monkeypatch.delenv("GITHUB_SHA", raising=False)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(archive.subprocess, "run", no_git)
    assert archive.code_version() == "unknown"


def test_status_counts_by_source_and_model(tmp_path, run, clock):
    a = tmp_path / "a.db"
    clock("2026-12-12T10:00:00+00:00")
    archive.add_captures([cap("x"), cap("y", ticker="INFY.NS")], "yahoo", run, a)
    archive.add_captures([cap("x")], "gdelt", run, a)
    archive.add_scores([scored(1), scored(2)], "m", "r1", run, a)
    archive.finish_run(run, a, 3, 2)
    st = archive.status(a)
    assert st["sources"] == [
        {"source": "gdelt", "captures": 1, "tickers": 1, "first_seen_from": "2026-12-12T10:00:00+00:00",
         "first_seen_to": "2026-12-12T10:00:00+00:00"},
        {"source": "yahoo", "captures": 2, "tickers": 2, "first_seen_from": "2026-12-12T10:00:00+00:00",
         "first_seen_to": "2026-12-12T10:00:00+00:00"}]
    assert st["models"] == [{"model": "m", "model_revision": "r1", "scores": 2}]
    assert st["runs"] == 1 and st["digest"] == archive.digest(a)
