"""Append-only, point-in-time archive of captured headlines and their scores.

The headline database (``finpulse.storage``) keeps one row per headline with
one score. The archive keeps the record: what was captured, from which
source, when this project first stored it, and every score that any model
version gave it. Rows are only ever inserted:

    captures   one row per (source, ticker, title), with ``first_seen_at``
    scores     one row per (capture, model, model revision)
    runs       one row per command that wrote to the archive

UPDATE and DELETE are refused by triggers, and scoring a headline again with
a new model adds a row instead of changing one. Each capture and score
carries a hash of its own content; ``verify`` lists rows that no longer match
their hash, and ``digest`` reduces the archive to one hash that can be
published to date its state without publishing its content.

The triggers guard against bugs and accidents. They do not stop someone who
edits the file directly, which is what ``verify`` and a published digest are
for.

The archive holds third-party headline text and lives outside the repository.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import sqlite3
import subprocess
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from finpulse.config import ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS captures (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    source         TEXT NOT NULL,     -- 'yahoo', 'gdelt', ...
    ticker         TEXT NOT NULL,
    title          TEXT NOT NULL,
    publisher      TEXT,
    link           TEXT,
    published_at   TEXT,              -- ISO-8601 UTC, if the source gives a publish time
    source_seen_at TEXT,              -- ISO-8601 UTC, when the source itself recorded the item
    first_seen_at  TEXT NOT NULL,     -- ISO-8601 UTC, when this project first stored it
    origin         TEXT NOT NULL,     -- 'live', or 'import:<file>' for rows copied from an older store
    run_id         TEXT NOT NULL,
    record_hash    TEXT NOT NULL,
    UNIQUE (source, ticker, title)
);
CREATE TABLE IF NOT EXISTS scores (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    capture_id     INTEGER NOT NULL REFERENCES captures (id),
    model          TEXT NOT NULL,
    model_revision TEXT NOT NULL,     -- version of the weights, or 'unknown'
    scored_at      TEXT NOT NULL,     -- ISO-8601 UTC
    label          TEXT NOT NULL,
    confidence     REAL NOT NULL,
    p_positive     REAL NOT NULL,
    p_negative     REAL NOT NULL,
    p_neutral      REAL NOT NULL,
    score          REAL NOT NULL,
    run_id         TEXT NOT NULL,
    record_hash    TEXT NOT NULL,
    UNIQUE (capture_id, model, model_revision)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id         TEXT PRIMARY KEY,
    command        TEXT NOT NULL,
    started_at     TEXT NOT NULL,
    finished_at    TEXT NOT NULL,
    code_version   TEXT NOT NULL,
    captures_added INTEGER NOT NULL,
    scores_added   INTEGER NOT NULL,
    window_start   TEXT,              -- first and last source file covered, where that applies
    window_end     TEXT,
    note           TEXT
);
CREATE INDEX IF NOT EXISTS idx_captures_ticker_seen ON captures (ticker, first_seen_at);
CREATE INDEX IF NOT EXISTS idx_scores_capture ON scores (capture_id);
"""
SCHEMA += "".join(
    f"CREATE TRIGGER IF NOT EXISTS {table}_no_{verb.lower()} BEFORE {verb} ON {table} "
    f"BEGIN SELECT RAISE(ABORT, 'the archive is append-only'); END;\n"
    for table in ("captures", "scores", "runs") for verb in ("UPDATE", "DELETE"))

CAPTURE_FIELDS = ["source", "ticker", "title", "publisher", "link", "published_at",
                  "source_seen_at", "first_seen_at", "origin", "run_id"]
SCORE_FIELDS = ["capture_id", "model", "model_revision", "scored_at", "label", "confidence",
                "p_positive", "p_negative", "p_neutral", "score", "run_id"]
RUN_FIELDS = ["run_id", "command", "started_at", "finished_at", "code_version",
              "captures_added", "scores_added", "window_start", "window_end", "note"]


def connect(path: Path | str) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    # Without this, INSERT OR REPLACE removes the old row without firing the DELETE trigger.
    conn.execute("PRAGMA recursive_triggers = ON")
    return conn


def record_hash(values) -> str:
    """SHA-256 of the row's fields as compact JSON. NaN and infinity are refused."""
    text = json.dumps(list(values), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean(value) -> str | None:
    """Stripped text, or None for a missing value (None, NaN or blank)."""
    if value is None or value != value:
        return None
    return str(value).strip() or None


def _insert(table: str, fields: list[str], records: list[tuple], path) -> int:
    if not records:
        return 0
    cols = fields + ["record_hash"]
    sql = (f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) "
           f"VALUES ({', '.join('?' for _ in cols)})")
    with closing(connect(path)) as conn, conn:
        before = conn.total_changes
        conn.executemany(sql, records)
        return conn.total_changes - before


def code_version() -> str:
    """Commit of the code that is running, with '+local' if the tree has uncommitted changes."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        def git(*args):
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                                  text=True, timeout=10, check=True).stdout.strip()
        return git("rev-parse", "HEAD") + ("+local" if git("status", "--porcelain") else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def start_run(command: str) -> dict:
    return {"run_id": uuid.uuid4().hex, "command": command, "started_at": _now()}


def finish_run(run: dict, path, captures_added: int = 0, scores_added: int = 0,
               window: tuple[str | None, str | None] = (None, None), note: str | None = None) -> None:
    """Record a finished run. Written last, so a run that crashed leaves no row."""
    values = (run["run_id"], run["command"], run["started_at"], _now(), code_version(),
              captures_added, scores_added, window[0], window[1], note)
    with closing(connect(path)) as conn, conn:
        conn.execute(f"INSERT INTO runs ({', '.join(RUN_FIELDS)}) "
                     f"VALUES ({', '.join('?' for _ in RUN_FIELDS)})", values)


def add_captures(rows: list[dict], source: str, run: dict, path, origin: str = "live") -> int:
    """Store captured headlines; one already held for the same source and ticker is left as it is.

    ``first_seen_at`` is now unless a row brings its own (an import from an
    older store). Returns the number of new rows.
    """
    now = _now()
    records = []
    for r in rows:
        ticker, title = _clean(r.get("ticker")), _clean(r.get("title"))
        if not ticker or not title:
            continue
        values = [source, ticker, title, _clean(r.get("publisher")), _clean(r.get("link")),
                  _clean(r.get("published_at")), _clean(r.get("source_seen_at")),
                  _clean(r.get("first_seen_at")) or now, origin, run["run_id"]]
        records.append((*values, record_hash(values)))
    return _insert("captures", CAPTURE_FIELDS, records, path)


def add_scores(rows: list[dict], model: str, revision: str, run: dict, path) -> int:
    """Store scores for captures. A capture already scored by this model revision is left as it is."""
    now = _now()
    records = []
    for r in rows:
        values = [int(r["capture_id"]), model, revision, _clean(r.get("scored_at")) or now,
                  str(r["label"]), *(float(r[k]) for k in
                                     ("confidence", "p_positive", "p_negative", "p_neutral", "score")),
                  run["run_id"]]
        records.append((*values, record_hash(values)))
    return _insert("scores", SCORE_FIELDS, records, path)


def unscored(model: str, revision: str, path) -> list[tuple[int, str]]:
    """(capture id, title) of every capture this model revision has not scored yet."""
    with closing(connect(path)) as conn:
        return conn.execute(
            "SELECT c.id, c.title FROM captures c WHERE NOT EXISTS (SELECT 1 FROM scores s "
            "WHERE s.capture_id = c.id AND s.model = ? AND s.model_revision = ?) ORDER BY c.id",
            (model, revision)).fetchall()


def import_headlines(db: Path | str, path, run: dict) -> tuple[int, int]:
    """Copy the headline database into the archive: captures added, scores added.

    Its rows all came from Yahoo. Each keeps the time it was first stored
    there as ``first_seen_at``; the model revision was not recorded then, so
    it is 'unknown'. Safe to rerun: rows already in the archive are skipped.
    """
    from finpulse import storage

    heads = storage.load_headlines(path=db).to_dict("records")
    origin = f"import:{Path(db).name}"
    added = add_captures([{**h, "first_seen_at": h["fetched_at"]} for h in heads],
                         "yahoo", run, path, origin=origin)
    with closing(connect(path)) as conn:
        ids = {(t, title): i for i, t, title in conn.execute(
            "SELECT id, ticker, title FROM captures WHERE source = 'yahoo'")}
    by_model: dict[str, list[dict]] = {}
    for h in heads:
        key = (_clean(h["ticker"]), _clean(h["title"]))
        if key in ids:
            by_model.setdefault(h["model"], []).append(
                {**h, "capture_id": ids[key], "scored_at": h["fetched_at"]})
    scored = sum(add_scores(rows, model, "unknown", run, path) for model, rows in by_model.items())
    return added, scored


def gdelt_rows(cache: Path | str, timestamps: list[str]) -> list[dict]:
    """Capture rows from cached GDELT files: one per Nifty 50 company a title names.

    GDELT gives no publish time. ``source_seen_at`` is the time of the
    15-minute file the record arrived in.
    """
    from finpulse.gdelt import match_tickers

    rows = []
    for ts in timestamps:
        file = Path(cache) / "records" / f"{ts}.csv.gz"
        if not file.exists():
            continue
        with gzip.open(file, "rt", newline="", encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                seen = datetime.strptime(rec["date"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                for ticker in match_tickers(rec["title"]):
                    rows.append({"ticker": ticker, "title": rec["title"], "publisher": rec["domain"],
                                 "link": rec["url"], "source_seen_at": seen.isoformat(timespec="seconds")})
    return rows


def last_window_end(command: str, path) -> str | None:
    """``window_end`` of the latest finished run of this command, if there is one."""
    with closing(connect(path)) as conn:
        row = conn.execute("SELECT MAX(window_end) FROM runs WHERE command = ?", (command,)).fetchone()
    return row[0]


def verify(path) -> dict[str, list[int]]:
    """Ids of captures and scores whose content no longer matches the stored hash."""
    bad = {}
    with closing(connect(path)) as conn:
        for table, fields in (("captures", CAPTURE_FIELDS), ("scores", SCORE_FIELDS)):
            cur = conn.execute(f"SELECT id, record_hash, {', '.join(fields)} FROM {table} ORDER BY id")
            bad[table] = [row[0] for row in cur if record_hash(row[2:]) != row[1]]
    return bad


def digest(path) -> str:
    """One SHA-256 over every row hash, in insertion order: captures, then scores."""
    h = hashlib.sha256()
    with closing(connect(path)) as conn:
        for table in ("captures", "scores"):
            h.update(table.encode())
            for (row_hash,) in conn.execute(f"SELECT record_hash FROM {table} ORDER BY id"):
                h.update(row_hash.encode())
    return h.hexdigest()


def status(path) -> dict:
    """Counts by source and by model, the number of runs, and the digest."""
    with closing(connect(path)) as conn:
        sources = [dict(zip(("source", "captures", "tickers", "first_seen_from", "first_seen_to"), row))
                   for row in conn.execute(
                       "SELECT source, COUNT(*), COUNT(DISTINCT ticker), MIN(first_seen_at), "
                       "MAX(first_seen_at) FROM captures GROUP BY source ORDER BY source")]
        models = [dict(zip(("model", "model_revision", "scores"), row)) for row in conn.execute(
            "SELECT model, model_revision, COUNT(*) FROM scores GROUP BY model, model_revision "
            "ORDER BY model, model_revision")]
        runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    return {"sources": sources, "models": models, "runs": runs, "digest": digest(path)}
