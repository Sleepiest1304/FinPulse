"""Command-line interface: ``python -m finpulse <command>``.

Commands:
    collect  [TICKER ...] [--db PATH] [--pause SECONDS]
        Fetch headlines, score new ones with FinBERT, store them in SQLite.
        Defaults to all Nifty 50 tickers. Exits 1 only if every ticker fails.
    backtest [--db PATH] [--out DIR]
        Compare stored sentiment with forward returns; writes
        backtest_summary.csv and backtest_panel.csv.
    evaluate [--subsets ...] [--models ...] [--out DIR] [--labelled CSV]
        Compare FinBERT, VADER and a majority baseline on Financial
        PhraseBank; writes model_eval.json and model_eval.md. With
        --labelled, instead compare majority, VADER, FinBERT and a zero-shot
        model on a labelled set (labels drafted with an LLM, reviewed by the
        author); writes model_eval_indian.{json,md}. --alternatives reruns the
        scoring with borderline labels swapped.
    tagger-eval --labelled CSV [--alternatives CSV] [--out DIR]
        Check the rule-based event-type tagger against labelled headlines;
        writes event_tagger_eval.{json,md}.
    eventstudy --prices CSV --earnings CSV [--db PATH] [--out DIR] [--perm N]
        Run the pre-registered v3 tests (docs/v3-preregistration.md) on
        locally saved price and earnings files; writes v3_*.csv summaries.
    gdelt-pull --cache DIR [--start TS] [--end TS] [--workers N]
        Resumable pull of Indian-outlet GDELT GKG records into a cache outside
        the repository, with a per-file manifest.
    replicate-h3 --cache DIR --prices CSV --earnings CSV --scores CSV [--sessions-only] [--run]
        Report the H3 replication counts; with --run, run the registered test
        once and write v3_replication*.
    fetch-v3-data --out DIR [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--pause SECONDS]
        Download the eventstudy / replicate-h3 inputs from Yahoo Finance into a
        directory outside the repository: prices_v3.csv and earnings_v3.csv.
        The committed results used files downloaded on 2026-11-25 (no ITC,
        JSWSTEEL or TRENT prices); Yahoo revises its data, so a fresh download
        will not reproduce them exactly.
    archive-import --archive PATH [--db PATH]
        Copy the headline database into the append-only archive (safe to rerun).
    archive-gdelt --archive PATH --cache DIR [--start TS] [--end TS] [--workers N]
        Add recent GDELT headlines that name a Nifty 50 company to the archive.
        Starts where the last run stopped, or one day back the first time.
    archive-score --archive PATH
        Score archived headlines that the current FinBERT weights have not scored.
    archive-status --archive PATH
        Counts by source and model, a hash check of every row, and the digest.

    The archive holds headline text and must live outside the repository. Its
    path comes from --archive or the FINPULSE_ARCHIVE environment variable.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from finpulse.config import (ARCHIVE_PATH, DB_PATH, FINBERT_MODEL, NIFTY50, RESULTS_DIR, ROOT,
                             validate_ticker)

V3_DATA_CAVEAT = ("The committed results were computed from files downloaded on 2026-11-25, which ended on "
                  "that date and had no prices for ITC, JSWSTEEL or TRENT. Yahoo also revises adjusted prices "
                  "and earnings data, so a fresh download will not reproduce them exactly.")


def _in_repo(*paths: Path) -> bool:
    """True if any path resolves inside the repository, where downloaded data must not go."""
    return any(p.resolve().is_relative_to(ROOT) for p in paths)


def cmd_collect(args) -> int:
    from finpulse.collect import collect

    summary = collect(args.tickers, args.db, args.pause)
    logging.info("done: %d fetched, %d new rows, %d failed tickers %s",
                 summary["fetched"], summary["new"], len(summary["failed"]), summary["failed"])
    if not summary["fetched"]:
        logging.error("no headlines fetched: Yahoo returned nothing for any ticker")
    return 0 if summary["fetched"] else 1


def cmd_backtest(args) -> int:
    import pandas as pd

    from finpulse import storage
    from finpulse.backtest import build_panel, summarize
    from finpulse.prices import fetch_prices

    heads = storage.load_headlines(path=args.db)
    if heads.empty:
        print("No headlines stored yet. Run `python -m finpulse collect` first.")
        return 1

    times = pd.to_datetime(heads["published_at"].fillna(heads["fetched_at"]),
                           utc=True, errors="coerce", format="ISO8601")
    start = (times.min() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    prices = fetch_prices(sorted(heads["ticker"].unique()), start=start)

    panel = build_panel(heads, prices)
    summary = summarize(panel)
    if summary.empty:
        print("No stored headline lines up with a downloaded price; nothing written.")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.out / "backtest_panel.csv", index=False)
    summary.to_csv(args.out / "backtest_summary.csv", index=False)

    print(f"{len(heads)} headlines, {heads['ticker'].nunique()} tickers, "
          f"{times.min():%Y-%m-%d} to {times.max():%Y-%m-%d}")
    with pd.option_context("display.width", 120, "display.float_format", "{:.3f}".format):
        print(summary[summary["ticker"] == "ALL"].to_string(index=False))
    print(f"Wrote {args.out / 'backtest_summary.csv'}")
    return 0


def cmd_evaluate(args) -> int:
    if args.labelled:
        return _evaluate_labelled(args)
    from finpulse.evaluation import CAVEAT, DATASET, evaluate, to_markdown

    rows = evaluate(args.subsets, args.models)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "dataset": DATASET, "finbert_model": FINBERT_MODEL, "caveat": CAVEAT,
           "results": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "model_eval.json").write_text(json.dumps(out, indent=2))
    table = to_markdown(rows)
    (args.out / "model_eval.md").write_text(table + f"\n\n> {CAVEAT}\n")
    print(table)
    return 0


def _evaluate_labelled(args) -> int:
    from collections import Counter

    import pandas as pd

    from finpulse import evaluation as ev

    df, dropped = ev.load_labelled(args.labelled)
    if df.empty:
        print("No usable labelled headlines.")
        return 1
    texts, y = df["title"].tolist(), df["label"].tolist()
    models = [m for m in args.models if m != "majority"]
    models = ["majority"] + models if "majority" in args.models else models
    if args.models == ["majority", "vader", "finbert"]:   # default: include zero-shot too
        models.append("zeroshot")
    preds = ev.predict(texts, models)
    rows = ev.score_labelled(y, models, preds)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "dataset": f"{args.labelled.name}: GDELT headlines from Indian outlets",
           "n": len(y), "dropped": dropped, "label_counts": dict(Counter(y)),
           "finbert_model": FINBERT_MODEL, "zeroshot_model": ev.ZEROSHOT_MODEL,
           "caveat": ev.LABELLED_CAVEAT, "results": rows}
    table = ev.to_markdown_ci(rows)
    md = table + f"\n\nn = {len(y)} ({dict(Counter(y))}), {dropped} rows dropped.\n"
    if args.alternatives:
        alt, swapped = ev.apply_alternatives(df, pd.read_csv(args.alternatives, dtype=str),
                                             "sentiment", ["record_id"], "label", ["id"])
        alt_rows = ev.score_labelled(alt["label"].tolist(), models, preds)
        cmp = ev.compare_rankings(rows, alt_rows)
        out["sensitivity"] = {"alternatives": args.alternatives.name, "swapped": swapped,
                              "results": alt_rows, "ranking": cmp}
        md += (f"\n### Sensitivity: {swapped} borderline labels swapped to their alternative\n\n"
               + ev.to_markdown_ci(alt_rows) + "\n\n"
               + ("Model ranking changes: " + ", ".join(m for m in ("accuracy", "macro_f1")
                                                         if cmp[m]["changed"])
                  if cmp["changed"] else "Model ranking is unchanged on accuracy and macro F1.")
               + "\n")
    md += f"\n> {ev.LABELLED_CAVEAT}\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "model_eval_indian.json").write_text(json.dumps(out, indent=2))
    (args.out / "model_eval_indian.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_tagger_eval(args) -> int:
    import pandas as pd

    from finpulse import evaluation as ev

    df = pd.read_csv(args.labelled, dtype=str)
    res = ev.evaluate_tagger(df, args.label_col)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "dataset": args.labelled.name, "caveat": ev.LABELLED_CAVEAT, **res}
    md = "### Event-type tagger vs labels\n\n" + ev.tagger_markdown(res) + "\n"
    if args.alternatives:
        alt, swapped = ev.apply_alternatives(df, pd.read_csv(args.alternatives, dtype=str),
                                             "event_type", ["ticker", "title"], args.label_col,
                                             ["id", "title"])
        alt_res = ev.evaluate_tagger(alt, args.label_col)
        out["sensitivity"] = {"alternatives": args.alternatives.name, "swapped": swapped, **alt_res}
        md += (f"\n### Sensitivity: {swapped} borderline labels swapped to their alternative\n\n"
               + ev.tagger_markdown(alt_res) + "\n")
    md += f"\n> {ev.LABELLED_CAVEAT}\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "event_tagger_eval.json").write_text(json.dumps(out, indent=2))
    (args.out / "event_tagger_eval.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_eventstudy(args) -> int:
    import pandas as pd

    from finpulse import storage
    from finpulse.eventstudy import build
    from finpulse.prices import closed_sessions
    from finpulse.v3tests import confirmatory, exploratory, robustness

    heads = storage.load_headlines(path=args.db)
    if heads.empty:
        print("No headlines stored yet.")
        return 1
    prices = pd.read_csv(args.prices, parse_dates=["date"]).set_index("date").sort_index()
    if args.last_close:
        prices = prices.loc[:args.last_close]
    if args.sessions_only:
        prices = closed_sessions(prices)
    earnings = pd.read_csv(args.earnings)
    data = build(heads, prices, earnings)
    ev, base = data["events"], data["base"]

    conf = confirmatory(ev, base, n_perm=args.perm)
    expl = exploratory(ev)
    rob = robustness(ev, base, data["ar"].index, n_perm=min(args.perm, 2000))
    tagged = data["tagged"]
    counts = {
        "headlines": int(len(heads)), "headlines_with_entry_day": int(len(tagged)),
        "repeats": int((~tagged["novel"]).sum()), "multi_ticker": int(tagged["multi_ticker"].sum()),
        "headline_types": tagged["event_type"].value_counts().to_dict(),
        "events": int(len(ev)), "events_with_novel_score": int(ev["score"].notna().sum()),
        "negative_events": int((ev["score"] < 0).sum()),
        "near_earnings": int(ev["near_earnings"].sum()),
        "events_with_surprise": int(ev["surprise"].notna().sum()),
        "terciles": ev["tercile"].value_counts().to_dict(),
        "no_news_stock_days": int(len(base)),
        "surprise_reference": data["ref"], "permutations": args.perm,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    conf.to_csv(args.out / "v3_confirmatory.csv", index=False)
    expl.to_csv(args.out / "v3_exploratory.csv", index=False)
    rob.to_csv(args.out / "v3_robustness.csv", index=False)
    (args.out / "v3_counts.json").write_text(json.dumps(counts, indent=2, default=float))

    cols = ["id", "n", "estimate", "ci_lo", "ci_hi", "p_cluster", "p_perm", "p_adj", "note"]
    with pd.option_context("display.width", 200, "display.max_colwidth", 70,
                           "display.float_format", "{:.4f}".format):
        print(json.dumps(counts, indent=2, default=float))
        print(conf[cols].to_string(index=False))
        print(expl[cols].to_string(index=False))
        print(rob[["variant"] + cols].to_string(index=False))
    return 0


def cmd_gdelt_pull(args) -> int:
    from finpulse.gdelt import pull

    if _in_repo(args.cache):
        print("Refusing to cache GDELT data inside the repository; pass a --cache outside it.")
        return 2
    stats = pull(args.start, args.end, args.cache, workers=args.workers, pause=args.pause,
                 progress_every=args.progress_every)
    print(f"done: {stats['done']} files this run, {stats['skipped_total']} skipped in total "
          f"(rerun to retry them)")
    return 0


def cmd_replicate_h3(args) -> int:
    import pandas as pd

    from finpulse import replication as rp
    from finpulse.gdelt import done_files, load_records, read_manifest

    if _in_repo(args.cache, args.scores):
        print("--cache and --scores hold headline text; keep them outside the repository.")
        return 2
    result_file = args.out / "v3_replication.json"
    if args.run and result_file.exists():
        print(f"{result_file} exists: the registered test has already been run once.")
        return 2
    manifest = read_manifest(args.cache / "manifest.csv")
    done = done_files(args.cache)
    pull_stats = {
        "files_in_manifest": len(manifest), "files_read": len(done),
        "files_skipped": sum(r["status"] == "skipped" for r in manifest.values()),
        "files_retried": sum(r["status"] == "retried" for r in manifest.values()),
        "gkg_records": sum(int(manifest[f]["records"]) for f in done),
        "indian_outlet_records": sum(int(manifest[f]["indian_records"]) for f in done),
    }
    records = load_records(args.cache)
    prices = pd.read_csv(args.prices, parse_dates=["date"]).set_index("date")
    if args.sessions_only:
        from finpulse.prices import closed_sessions
        prices = closed_sessions(prices.sort_index())
    earnings = pd.read_csv(args.earnings)
    universe = [c for c in prices.columns if c != "^NSEI"]
    heads = rp.to_headlines(records, universe)
    if heads.empty:
        print(f"No headline in {args.cache} names a company in {args.prices}; run gdelt-pull first.")
        return 1
    pull_stats["indian_outlet_records_after_url_dedup"] = int(
        records.sort_values(["date", "record_id"]).drop_duplicates("url").shape[0])

    scores = pd.read_csv(args.scores) if args.scores.exists() else pd.DataFrame(columns=["title", "score"])
    missing = sorted(set(heads["title"]) - set(scores["title"]))
    if missing:
        print(f"scoring {len(missing)} new titles with FinBERT ...", flush=True)
        scores = pd.concat([scores, rp.score_titles(missing)], ignore_index=True)
        args.scores.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.scores, index=False)
    heads = rp.attach_scores(heads, scores)
    data = rp.build_sample(heads, prices, earnings)
    counts = rp.counts(data, heads, pull_stats)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "v3_replication_counts.json").write_text(json.dumps(counts, indent=2, default=float))
    print(json.dumps(counts, indent=2, default=float))
    if not counts["sufficient"]:
        print("VERDICT: underpowered, not tested (a tercile group has fewer than 15 events)")
        return 0
    if not args.run:
        print("Counts only. H3 has not been run; pass --run to run it once.")
        return 0

    from finpulse import storage
    from finpulse.eventstudy import build

    h3 = rp.run_h3(data["events"], n_perm=args.perm)
    single = rp.build_sample(heads[heads["n_named"] == 1], prices, earnings)["events"]
    orig = build(storage.load_headlines(path=args.orig_db), prices, earnings)["events"]
    expl = rp.exploratory(data["events"], single, orig, n_perm=args.perm)
    result_file.write_text(json.dumps({"h3": h3, "exploratory": expl.to_dict("records"),
                                       "counts": counts}, indent=2, default=float))
    expl.to_csv(args.out / "v3_replication_exploratory.csv", index=False)
    print(json.dumps(h3, indent=2, default=float))
    print(expl.to_string(index=False))
    print(f"VERDICT: {h3['verdict']}")
    return 0


def cmd_fetch_v3_data(args) -> int:
    """Download prices_v3.csv and earnings_v3.csv, the eventstudy inputs (see V3_DATA_CAVEAT)."""
    from finpulse.earnings import fetch_earnings
    from finpulse.eventstudy import INDEX
    from finpulse.prices import fetch_prices

    if _in_repo(args.out):
        print("Refusing to write downloaded data inside the repository; pass an --out outside it.")
        return 2
    prices = fetch_prices(NIFTY50, start=args.start, end=args.end, index=INDEX).dropna(axis=1, how="all")
    earnings, no_earnings = fetch_earnings(NIFTY50, pause=args.pause)
    if INDEX not in prices.columns or earnings.empty:
        print(f"Yahoo returned no {INDEX} prices or no earnings; nothing written.")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.out / "prices_v3.csv", index_label="date")
    earnings.to_csv(args.out / "earnings_v3.csv", index=False)
    no_prices = [t for t in NIFTY50 if t not in prices.columns]
    print(f"prices: {prices.shape[1] - 1} tickers + {INDEX}, {len(prices)} days; "
          f"earnings: {earnings['ticker'].nunique()} tickers, {len(earnings)} rows; "
          f"failed: prices {no_prices}, earnings {no_earnings}")
    print(V3_DATA_CAVEAT)
    return 0


def _archive_path(args) -> Path | None:
    """The archive path, or None (after saying why) if it is missing or inside the repository."""
    if args.archive is None:
        print("No archive path: pass --archive or set FINPULSE_ARCHIVE.")
    elif _in_repo(args.archive):
        print("The archive holds headline text; keep it outside the repository.")
    else:
        return args.archive
    return None


def cmd_archive_import(args) -> int:
    from finpulse import archive

    path = _archive_path(args)
    if path is None:
        return 2
    if not args.db.exists():
        print(f"No headline database at {args.db}.")
        return 1
    run = archive.start_run("archive-import")
    captures, scores = archive.import_headlines(args.db, path, run)
    archive.finish_run(run, path, captures, scores, note=f"from {args.db.name}")
    print(f"{captures} captures and {scores} scores added from {args.db.name}")
    return 0


GKG_FMT = "%Y%m%d%H%M%S"


def gdelt_window(start: str | None, end: str | None, last: str | None, now: datetime) -> tuple[str, str]:
    """First and last GKG timestamp to fetch.

    Without ``start``, carry on from the file after ``last`` (the last one a
    previous run covered), or go one day back if there was no previous run.
    Without ``end``, stop at the newest file GDELT is likely to have posted:
    each 15-minute file appears a few minutes after its slot.
    """
    def floor(t):
        return t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)

    if not end:
        end = floor(now - timedelta(minutes=20)).strftime(GKG_FMT)
    if not start and last:
        start = (datetime.strptime(last, GKG_FMT) + timedelta(minutes=15)).strftime(GKG_FMT)
    elif not start:
        start = floor(now - timedelta(days=1)).strftime(GKG_FMT)
    return start, end


def cmd_archive_gdelt(args) -> int:
    from finpulse import archive
    from finpulse.gdelt import done_files, gkg_timestamps, pull

    path = _archive_path(args)
    if path is None:
        return 2
    if _in_repo(args.cache):
        print("Refusing to cache GDELT data inside the repository; pass a --cache outside it.")
        return 2
    start, end = gdelt_window(args.start, args.end, archive.last_window_end("archive-gdelt", path),
                              datetime.now(timezone.utc).replace(tzinfo=None))
    if start > end:
        print(f"Nothing to fetch: no GDELT file from {start} to {end}.")
        return 0

    run = archive.start_run("archive-gdelt")
    pull(start, end, args.cache, workers=args.workers, pause=args.pause)
    wanted, done = gkg_timestamps(start, end), done_files(args.cache)
    read = [ts for ts in wanted if ts in done]
    if not read:
        print(f"GDELT has no file from {start} to {end} yet; nothing recorded.")
        return 0
    # Files missing at the end of the window are not posted yet, so the window stops at the last
    # one read and the next run starts after it. A file missing before that is a gap.
    covered = read[-1]
    gaps = wanted.index(covered) + 1 - len(read)
    rows = archive.gdelt_rows(args.cache, read)
    added = archive.add_captures(rows, "gdelt", run, path)
    archive.finish_run(run, path, captures_added=added, window=(start, covered),
                       note=f"{gaps} files skipped")
    print(f"GDELT files {start} to {covered}: {len(rows)} headlines name a Nifty 50 company, "
          f"{added} new; {gaps} files skipped")
    if covered < end:
        print(f"Files after {covered} are not posted yet; the next run starts there.")
    if gaps:
        print(f"Rerun with --start {start} --end {covered} to retry the skipped files.")
    return 0


def cmd_archive_score(args) -> int:
    from finpulse import archive
    from finpulse.sentiment import get_sentiment, model_revision

    path = _archive_path(args)
    if path is None:
        return 2
    revision = model_revision()
    todo = archive.unscored(FINBERT_MODEL, revision, path)
    if not todo:
        print(f"Nothing to score: every capture has a {FINBERT_MODEL} score at revision {revision}.")
        return 0
    run = archive.start_run("archive-score")
    results = get_sentiment([title for _, title in todo])
    rows = [{"capture_id": cid, **res} for (cid, _), res in zip(todo, results, strict=True)]
    added = archive.add_scores(rows, FINBERT_MODEL, revision, run, path)
    archive.finish_run(run, path, scores_added=added, note=f"{FINBERT_MODEL}@{revision}")
    print(f"{added} scores added ({FINBERT_MODEL}, revision {revision})")
    return 0


def cmd_archive_status(args) -> int:
    from finpulse import archive

    path = _archive_path(args)
    if path is None:
        return 2
    if not path.exists():
        print(f"No archive at {path} yet.")
        return 1
    st, bad = archive.status(path), archive.verify(path)
    for s in st["sources"]:
        print(f"{s['source']}: {s['captures']} captures, {s['tickers']} tickers, "
              f"first seen {s['first_seen_from']} to {s['first_seen_to']}")
    for m in st["models"]:
        print(f"{m['model']} (revision {m['model_revision']}): {m['scores']} scores")
    print(f"{st['runs']} runs recorded")
    changed = len(bad["captures"]) + len(bad["scores"])
    if changed:
        print(f"HASH CHECK FAILED: captures {bad['captures']}, scores {bad['scores']} "
              "no longer match their stored hash.")
        return 1
    print("hash check: every row matches its stored hash")
    print(f"digest: {st['digest']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m finpulse",
                                     description="FinPulse: Nifty 50 news sentiment.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect", help="fetch, score and store headlines")
    p.add_argument("tickers", nargs="*", help="defaults to all Nifty 50")
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--pause", type=float, default=1.0, help="seconds between tickers")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("backtest", help="sentiment vs forward returns")
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("evaluate", help="FinBERT vs baselines on Financial PhraseBank")
    p.add_argument("--subsets", nargs="+", default=["allagree", "50agree"])
    p.add_argument("--models", nargs="+", default=["majority", "vader", "finbert"],
                   choices=["majority", "vader", "finbert", "zeroshot"])
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.add_argument("--labelled", type=Path, default=None,
                   help="CSV of record_id,title,label to evaluate instead of PhraseBank")
    p.add_argument("--alternatives", type=Path, default=None,
                   help="with --labelled: CSV of borderline items (sheet,id,title,label_used,"
                        "plausible_alternative) for a label-sensitivity rerun")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("gdelt-pull", help="resumable pull of Indian-outlet GDELT GKG records")
    p.add_argument("--start", default="20260101000000", help="first GKG timestamp (UTC)")
    p.add_argument("--end", default="20261124234500", help="last GKG timestamp (UTC)")
    p.add_argument("--cache", type=Path, required=True, help="directory outside the repo")
    p.add_argument("--workers", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--pause", type=float, default=0.5, help="seconds each worker waits per file")
    p.add_argument("--progress-every", type=int, default=300)
    p.set_defaults(func=cmd_gdelt_pull)

    p = sub.add_parser("replicate-h3", help="pre-registered H3 replication on GDELT headlines")
    p.add_argument("--cache", type=Path, required=True, help="gdelt-pull cache directory")
    p.add_argument("--prices", type=Path, required=True)
    p.add_argument("--earnings", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True,
                   help="FinBERT score cache CSV (title,score), kept outside the repo")
    p.add_argument("--orig-db", type=Path, default=DB_PATH,
                   help="frozen original database, for exploratory check E1")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.add_argument("--perm", type=int, default=10_000)
    p.add_argument("--run", action="store_true",
                   help="run the registered test (once); without it only counts are reported")
    p.add_argument("--sessions-only", action="store_true",
                   help="drop holiday rows that repeat the previous closes (the registered run kept them)")
    p.set_defaults(func=cmd_replicate_h3)

    p = sub.add_parser("tagger-eval", help="rule-based event-type tagger vs labels")
    p.add_argument("--labelled", type=Path, required=True,
                   help="CSV with ticker,title,multi_ticker and a label column")
    p.add_argument("--label-col", default="event_type_hand")
    p.add_argument("--alternatives", type=Path, default=None,
                   help="CSV of borderline items for a label-sensitivity rerun")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.set_defaults(func=cmd_tagger_eval)

    p = sub.add_parser("eventstudy", help="pre-registered v3 event study")
    p.add_argument("--prices", type=Path, required=True, help="CSV: date + one column per ticker + ^NSEI")
    p.add_argument("--earnings", type=Path, required=True, help="CSV from yfinance get_earnings_dates")
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.add_argument("--perm", type=int, default=10_000, help="permutations per confirmatory test")
    p.add_argument("--last-close", help="drop price rows after this date (the registered run kept all)")
    p.add_argument("--sessions-only", action="store_true",
                   help="drop holiday rows that repeat the previous closes (the registered run kept them)")
    p.set_defaults(func=cmd_eventstudy)

    p = sub.add_parser("fetch-v3-data", help="download the eventstudy price and earnings files",
                       description="Download prices_v3.csv and earnings_v3.csv from Yahoo Finance. "
                                   + V3_DATA_CAVEAT)
    p.add_argument("--out", type=Path, required=True, help="directory outside the repo")
    p.add_argument("--start", default="2025-11-01", help="first price date (the registered start)")
    p.add_argument("--end", help="stop before this price date (default: today)")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between earnings requests")
    p.set_defaults(func=cmd_fetch_v3_data)

    archive_help = "archive file outside the repo (default: FINPULSE_ARCHIVE)"
    p = sub.add_parser("archive-import", help="copy the headline database into the archive")
    p.add_argument("--archive", type=Path, default=ARCHIVE_PATH, help=archive_help)
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.set_defaults(func=cmd_archive_import)

    p = sub.add_parser("archive-gdelt", help="add recent GDELT headlines to the archive")
    p.add_argument("--archive", type=Path, default=ARCHIVE_PATH, help=archive_help)
    p.add_argument("--cache", type=Path, required=True,
                   help="directory outside the repo; not the replication's gdelt-pull cache")
    p.add_argument("--start", help="first GKG timestamp (default: after the last run, or one day back)")
    p.add_argument("--end", help="last GKG timestamp (default: the latest file GDELT has posted)")
    p.add_argument("--workers", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--pause", type=float, default=0.5, help="seconds each worker waits per file")
    p.set_defaults(func=cmd_archive_gdelt)

    p = sub.add_parser("archive-score", help="score archived headlines not yet scored")
    p.add_argument("--archive", type=Path, default=ARCHIVE_PATH, help=archive_help)
    p.set_defaults(func=cmd_archive_score)

    p = sub.add_parser("archive-status", help="archive counts, hash check and digest")
    p.add_argument("--archive", type=Path, default=ARCHIVE_PATH, help=archive_help)
    p.set_defaults(func=cmd_archive_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "collect":
        try:
            args.tickers = [validate_ticker(t) for t in args.tickers] or list(NIFTY50)
        except ValueError as exc:
            parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
