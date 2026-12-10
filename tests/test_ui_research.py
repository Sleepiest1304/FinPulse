import json

import pandas as pd
import pytest

from ui import research as rs

TESTS_CSV = """id,family,question,n,clusters_date,clusters_ticker,estimate,ci_lo,ci_hi,p_cluster,p_perm,note,p_adj
H1,confirmatory,Mean CAR,55,40,28,0.0019,-0.0107,0.0145,0.76,0.68,,0.76
H2,confirmatory,Slope,9591,249,47,0.4768,0.0543,0.8992,0.0278,0.039,55 vs 9536,0.0835
H3,confirmatory,Top minus bottom,35,31,21,0.0227,0.0117,0.0337,0.00033,0.0036,"top 19, bottom 16",0.0013
S2,exploratory,Mean CAR,6,,,,,,,,n too small,
"""

H3_REP = {"id": "H3-rep", "n": 830, "clusters_date": 212, "clusters_ticker": 44,
          "estimate": 0.0007, "ci_lo": -0.0029, "ci_hi": 0.0043, "p_cluster": 0.697,
          "p_perm": 0.624, "note": "top 472, bottom 358", "p_one_sided": 0.348,
          "same_sign": True, "p_below": False, "at_least_half": False,
          "verdict": "not replicated", "original_estimate": 0.0227, "min_effect": 0.01135}


@pytest.fixture
def tests_df(tmp_path):
    (tmp_path / "tests.csv").write_text(TESTS_CSV)
    return rs.load_csv("tests.csv", tmp_path)


def test_loaders_return_none_for_a_missing_file(tmp_path):
    assert rs.load_json("absent.json", tmp_path) is None
    assert rs.load_csv("absent.csv", tmp_path) is None


def test_load_json_reads_the_file(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"h3": {"verdict": "not replicated"}}))
    assert rs.load_json("x.json", tmp_path)["h3"]["verdict"] == "not replicated"


@pytest.mark.parametrize("p, shown", [
    (0.000332, "0.0003"), (0.0036, "0.0036"), (0.0278, "0.028"), (0.0903, "0.090"),
    (0.697, "0.70"), (1.0, "1.00"), (float("nan"), "n/a"), (None, "n/a"),
])
def test_fmt_p(p, shown):
    assert rs.fmt_p(p) == shown


def test_fmt_ci():
    assert rs.fmt_ci(0.40667, 0.56667) == "[0.407, 0.567]"
    assert rs.fmt_ci(0.66975, 0.83, digits=2) == "[0.67, 0.83]"


def test_returns_are_shown_in_percentage_points():
    row = {"id": "H1", "estimate": 0.0019, "ci_lo": -0.0107, "ci_hi": 0.0145}
    assert rs.estimate_and_ci(row) == ("+0.19 pp", "[−1.07, +1.45]")


def test_slopes_are_not_multiplied():
    h2 = {"id": "H2", "estimate": 0.4768, "ci_lo": 0.0543, "ci_hi": 0.8992}
    assert rs.estimate_and_ci(h2) == ("+0.48", "[+0.05, +0.90]")
    s14 = {"id": "S14", "estimate": -0.00047, "ci_lo": -0.00074, "ci_hi": -0.0002}
    assert rs.estimate_and_ci(s14) == ("−0.0005", "[−0.0007, −0.0002]")


def test_tests_table(tests_df):
    t = rs.tests_table(tests_df, "p (Holm)").set_index("Test")
    assert list(t.columns) == ["Question", "n", "Estimate", "95% CI", "p (clustered)",
                               "p (permutation)", "p (Holm)", "Note"]
    assert t.loc["H1", "Estimate"] == "+0.19 pp" and t.loc["H1", "Note"] == ""
    assert t.loc["H2", "Estimate"] == "+0.48" and t.loc["H2", "n"] == 9591
    assert t.loc["H3", "95% CI"] == "[+1.17, +3.37]" and t.loc["H3", "p (Holm)"] == "0.0013"


def test_tests_table_marks_untested_rows(tests_df):
    row = rs.tests_table(tests_df, "p (BH)").set_index("Test").loc["S2"]
    assert (row["Estimate"], row["95% CI"]) == ("not tested", "")
    assert row["p (clustered)"] == row["p (BH)"] == "n/a"
    assert row["Note"] == "n too small"


def test_tests_table_keeps_the_variant(tests_df):
    t = rs.tests_table(tests_df.assign(variant="winsorised"), "p (Holm)")
    assert t.columns[0] == "Variant" and set(t["Variant"]) == {"winsorised"}


def test_replication_comparison(tests_df):
    original = tests_df[tests_df["id"] == "H3"].iloc[0]
    t = rs.replication_comparison(original, H3_REP).set_index("Measure")
    orig, rep = t["Original (Yahoo headlines)"], t["Replication (GDELT headlines)"]
    assert orig["Events"] == "35 (top 19, bottom 16)" and rep["Events"] == "830 (top 472, bottom 358)"
    assert orig["Tickers / dates"] == "21 / 31" and rep["Tickers / dates"] == "44 / 212"
    assert orig["Top minus bottom CAR[0,1]"] == "+2.27 pp"
    assert rep["Top minus bottom CAR[0,1]"] == "+0.07 pp" and rep["95% CI"] == "[−0.29, +0.43]"
    assert orig["Clustered p, one-sided"] == "n/a" and rep["Clustered p, one-sided"] == "0.35"
    assert rep["Clustered p, two-sided"] == "0.70" and rep["Permutation p"] == "0.62"


def test_criteria_table():
    t = rs.criteria_table(H3_REP)
    assert list(t["Result"]) == ["Met (+0.07 pp)", "Not met (0.35)", "Not met (+0.07 pp)"]
    assert "(positive)" in t["Condition"][0] and "1.135 pp" in t["Condition"][2]
    met = rs.criteria_table({**H3_REP, "p_below": True, "at_least_half": True})
    assert all(r.startswith("Met") for r in met["Result"])


def test_counts_table():
    counts = {"files_read": 31486, "files_in_manifest": 31488, "indian_outlet_records": 941893,
              "tickers": 47, "ticker_headline_rows": 20928, "stock_day_events": 5266,
              "negative_events": 1685, "negative_after_earnings_exclusion": 1466,
              "negative_with_car_0_1_and_tercile": 830, "top_tercile": 472, "bottom_tercile": 358}
    t = rs.counts_table(counts).set_index("Step")["Count"]
    assert t["GKG files read"] == "31,486 of 31,488"
    assert t["Negative events"] == "1,685"
    assert t["Top tercile / bottom tercile"] == "472 / 358"


def test_checks_table():
    check = {"id": "E3", "n": 959, "estimate": -0.0017, "ci_lo": -0.005, "ci_hi": 0.0016,
             "p_cluster": 0.306, "p_perm": 0.256,
             "note": "earnings-window events kept; top 526, bottom 433"}
    row = rs.checks_table([check]).iloc[0]
    assert row["Check"] == "E3: earnings-window events kept"
    assert row["Events"] == "959 (top 526, bottom 433)"
    assert row["Top minus bottom"] == "−0.17 pp" and row["p (clustered)"] == "0.31"


def model_row(key, accuracy, macro_f1):
    return {"key": key, "model": key.upper(), "n": 150, "accuracy": accuracy, "macro_f1": macro_f1,
            "accuracy_ci": [accuracy - 0.08, accuracy + 0.08],
            "macro_f1_ci": [macro_f1 - 0.05, macro_f1 + 0.05]}


def test_model_table():
    t = rs.model_table([model_row("finbert", 0.7, 0.698)])
    assert t.loc[0, "model"] == "FINBERT" and t.loc[0, "accuracy"] == 0.7
    assert t.loc[0, "accuracy 95% CI"] == "[0.620, 0.780]"
    assert t.loc[0, "macro_f1 95% CI"] == "[0.648, 0.748]"


def test_ranking_lines_report_change_and_ties():
    data = {
        "results": [model_row("a", 0.7, 0.7), model_row("b", 0.5, 0.5), model_row("c", 0.5, 0.2)],
        "sensitivity": {"ranking": {
            "accuracy": {"original": ["a", "b", "c"], "alternative": ["a", "c", "b"], "changed": True},
            "macro_f1": {"original": ["a", "b", "c"], "alternative": ["a", "b", "c"], "changed": False},
        }},
    }
    accuracy, macro_f1 = rs.ranking_lines(data)
    assert accuracy.startswith("**Accuracy** ranking changed: A, B, C became A, C, B.")
    assert "tied" in accuracy
    assert macro_f1 == "**Macro F1** ranking unchanged: A, B, C."


def test_tagger_table():
    t = rs.tagger_table({"earnings": {"precision": 0.93, "recall": 0.96, "support": 26, "predicted": 27}})
    assert t.to_dict("records") == [{"type": "earnings", "labelled": 26, "tagged": 27,
                                     "precision": 0.93, "recall": 0.96}]


def test_committed_results_load_and_h3_is_not_replicated():
    confirmatory = rs.load_csv("v3_confirmatory.csv")
    replication = rs.load_json("v3_replication.json")
    assert replication["h3"]["verdict"] == "not replicated"
    assert list(confirmatory["id"]) == ["H1", "H2", "H3", "H4"]

    shown = rs.tests_table(confirmatory, "p (Holm)").set_index("Test")
    assert shown.loc["H3", "Estimate"] == "+2.27 pp" and shown.loc["H2", "Estimate"] == "+0.48"
    original = confirmatory[confirmatory["id"] == "H3"].iloc[0]
    assert len(rs.replication_comparison(original, replication["h3"])) == 7
    assert list(rs.criteria_table(replication["h3"])["Result"].str.split(" (", regex=False).str[0]) \
        == ["Met", "Not met", "Not met"]
    assert len(rs.counts_table(replication["counts"])) == 8
    assert list(rs.checks_table(replication["exploratory"])["Check"].str[:2]) == ["E1", "E2", "E3"]

    for name in ("v3_exploratory.csv", "v3_robustness.csv"):
        table = rs.tests_table(rs.load_csv(name), "p")
        assert "not tested" in set(table["Estimate"]) and table["Note"].notna().all()

    indian = rs.load_json("model_eval_indian.json")
    assert len(rs.model_table(indian["results"])) == len(rs.model_table(indian["sensitivity"]["results"])) == 4
    assert len(rs.ranking_lines(indian)) == 2
    assert len(rs.tagger_table(rs.load_json("event_tagger_eval.json")["per_class"])) == 6
