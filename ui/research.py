"""Loads the committed research results and shapes them into display tables.

No streamlit import, so this module can be unit-tested without it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from finpulse.config import RESULTS_DIR

# Tests whose estimate is a regression coefficient, shown as estimated.
# Every other estimate is a return and is shown in percentage points.
SLOPES = frozenset({"H2", "S11", "S12", "S14"})


def load_json(name: str, results_dir: Path | None = None) -> dict | None:
    """Parsed results file, or None if it is missing."""
    path = (results_dir or RESULTS_DIR) / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_csv(name: str, results_dir: Path | None = None) -> pd.DataFrame | None:
    """Results table, or None if the file is missing."""
    path = (results_dir or RESULTS_DIR) / name
    return pd.read_csv(path) if path.exists() else None


def fmt_p(p) -> str:
    """A p-value with enough digits to tell small values apart; "n/a" if missing."""
    if p is None or pd.isna(p):
        return "n/a"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def fmt_ci(lo: float, hi: float, digits: int = 3) -> str:
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def _signed(x: float, digits: int) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def estimate_and_ci(row) -> tuple[str, str]:
    """Estimate and 95% CI of one test as text: returns in pp, slopes as estimated.

    ``row`` is a CSV row or a JSON record with id, estimate, ci_lo and ci_hi.
    """
    if pd.isna(row["estimate"]):
        return "not tested", ""
    if row["id"] in SLOPES:
        scale, unit, digits = 1, "", 2 if abs(row["estimate"]) >= 0.01 else 4
    else:
        scale, unit, digits = 100, " pp", 2
    est, lo, hi = (_signed(row[k] * scale, digits) for k in ("estimate", "ci_lo", "ci_hi"))
    return est + unit, f"[{lo}, {hi}]"


def tests_table(df: pd.DataFrame, p_adj: str) -> pd.DataFrame:
    """One display row per test. ``p_adj`` is the heading for the adjusted p-value."""
    shown = [estimate_and_ci(row) for _, row in df.iterrows()]
    out = pd.DataFrame({
        "Test": df["id"],
        "Question": df["question"],
        "n": df["n"],
        "Estimate": [est for est, _ in shown],
        "95% CI": [ci for _, ci in shown],
        "p (clustered)": df["p_cluster"].map(fmt_p),
        "p (permutation)": df["p_perm"].map(fmt_p),
        p_adj: df["p_adj"].map(fmt_p),
        "Note": df["note"].fillna(""),
    })
    if "variant" in df:
        out.insert(0, "Variant", df["variant"])
    return out


def replication_comparison(original, h3) -> pd.DataFrame:
    """The original H3 (its row in v3_confirmatory.csv) beside the replication."""
    def column(r):
        est, ci = estimate_and_ci(r)
        return [f"{int(r['n'])} ({r['note']})",
                f"{int(r['clusters_ticker'])} / {int(r['clusters_date'])}",
                est, ci, fmt_p(r["p_cluster"]), fmt_p(r.get("p_one_sided")), fmt_p(r["p_perm"])]

    return pd.DataFrame({
        "Measure": ["Events", "Tickers / dates", "Top minus bottom CAR[0,1]", "95% CI",
                    "Clustered p, two-sided", "Clustered p, one-sided", "Permutation p"],
        "Original (Yahoo headlines)": column(original),
        "Replication (GDELT headlines)": column(h3),
    })


def criteria_table(h3: dict) -> pd.DataFrame:
    """The three replication conditions fixed in advance, as met / not met."""
    est = _signed(h3["estimate"] * 100, 2) + " pp"
    sign = "positive" if h3["original_estimate"] > 0 else "negative"
    rows = [
        (f"Same sign as the original ({sign})", h3["same_sign"], est),
        ("One-sided clustered p below 0.05", h3["p_below"], fmt_p(h3["p_one_sided"])),
        (f"Estimate at least {h3['min_effect'] * 100:.3f} pp, half the original",
         h3["at_least_half"], est),
    ]
    return pd.DataFrame([{"Condition": cond, "Result": f"{'Met' if ok else 'Not met'} ({value})"}
                         for cond, ok, value in rows])


def counts_table(c: dict) -> pd.DataFrame:
    """How the replication sample narrows from GDELT files to tested events."""
    rows = [
        ("GKG files read", f"{c['files_read']:,} of {c['files_in_manifest']:,}"),
        ("Records from Indian outlets", f"{c['indian_outlet_records']:,}"),
        (f"Ticker-headline rows naming a Nifty 50 company ({c['tickers']} tickers with prices)",
         f"{c['ticker_headline_rows']:,}"),
        ("Stock-day events", f"{c['stock_day_events']:,}"),
        ("Negative events", f"{c['negative_events']:,}"),
        ("Negative events after the earnings exclusion",
         f"{c['negative_after_earnings_exclusion']:,}"),
        ("Of those, in the top or bottom surprise tercile with a complete CAR[0,1]",
         f"{c['negative_with_car_0_1_and_tercile']:,}"),
        ("Top tercile / bottom tercile", f"{c['top_tercile']:,} / {c['bottom_tercile']:,}"),
    ]
    return pd.DataFrame(rows, columns=["Step", "Count"])


def checks_table(checks: list[dict]) -> pd.DataFrame:
    """The replication's exploratory checks. Each note reads "<what changed>; top N, bottom M"."""
    rows = []
    for r in checks:
        what, _, groups = r["note"].rpartition("; ")
        est, ci = estimate_and_ci(r)
        rows.append({"Check": f"{r['id']}: {what}", "Events": f"{r['n']} ({groups})",
                     "Top minus bottom": est, "95% CI": ci,
                     "p (clustered)": fmt_p(r["p_cluster"]),
                     "p (permutation)": fmt_p(r["p_perm"])})
    return pd.DataFrame(rows)


def model_table(results: list[dict]) -> pd.DataFrame:
    """Accuracy and macro F1 per model, each with its 95% CI as text."""
    return pd.DataFrame([{"model": r["model"], "n": r["n"],
                          "accuracy": r["accuracy"], "accuracy 95% CI": fmt_ci(*r["accuracy_ci"]),
                          "macro_f1": r["macro_f1"], "macro_f1 95% CI": fmt_ci(*r["macro_f1_ci"])}
                         for r in results])


def ranking_lines(data: dict) -> list[str]:
    """One sentence per metric: did the model ranking change after the label swap?"""
    names = {r["key"]: r["model"] for r in data["results"]}
    lines = []
    for metric, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro F1")):
        rank = data["sensitivity"]["ranking"][metric]
        before, after = (", ".join(names[k] for k in rank[which])
                         for which in ("original", "alternative"))
        if not rank["changed"]:
            lines.append(f"**{label}** ranking unchanged: {before}.")
            continue
        line = f"**{label}** ranking changed: {before} became {after}."
        if len({r[metric] for r in data["results"]}) < len(data["results"]):
            line += " Some models were exactly tied on this metric before the swap."
        lines.append(line)
    return lines


def tagger_table(per_class: dict) -> pd.DataFrame:
    """Per event type: headlines labelled, headlines tagged, precision and recall."""
    return pd.DataFrame([{"type": name, "labelled": c["support"], "tagged": c["predicted"],
                          "precision": c["precision"], "recall": c["recall"]}
                         for name, c in per_class.items()])
