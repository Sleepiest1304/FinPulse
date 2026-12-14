import streamlit as st

from ui import research

PREREG = "https://github.com/Sleepiest1304/FinPulse/blob/main/docs/v3-preregistration.md"


def table(df) -> None:
    st.dataframe(df, hide_index=True, width="stretch")


st.set_page_config(page_title="FinPulse: Research", layout="wide")
st.title("Research: a pre-registered event study")
st.markdown(
    "Does negative news mean something different for stocks whose latest earnings beat or "
    "missed expectations, and do post-news drops reverse over the following days? This is a "
    "pre-registered event study: the hypotheses, windows, groups and tests were written down in "
    f"the [pre-registration]({PREREG}) and committed before any test was run.\n\n"
    "**This is research on past data. It is not advice and it makes no forecasts.**"
)

confirmatory = research.load_csv("v3_confirmatory.csv")
replication = research.load_json("v3_replication.json")

st.header("Confirmatory tests (H1–H4)")
if confirmatory is None:
    st.info("No results yet: `results/v3_confirmatory.csv` is missing.")
else:
    table(research.tests_table(confirmatory, "p (Holm)"))
    st.caption(
        "CAR[a,b] is the stock's return minus the Nifty 50's, summed from trading day a to day b; "
        "day 0 is the first trading day on which the headline could be acted on. Estimates for "
        "H1, H3 and H4 are returns in percentage points (pp). H2 is a regression slope, shown as "
        "estimated. Clustered p-values use standard errors clustered by date and by ticker. "
        "p (Holm) is adjusted across the four tests.")
    corrected = research.load_csv("v3_erratum/v3_confirmatory.csv")
    if corrected is not None:
        with st.expander("Erratum (2026-12-10): two price rows that were not closing prices"):
            st.markdown(
                "A code review after publication found two rows in the price file that this run "
                "used as closing prices. The 2026-11-25 row was downloaded at 11:46 IST, while the "
                "market was open. 2026-01-15 was an NSE holiday on which the data source repeats "
                "the previous day's stock prices. The table above is the registered run and is "
                "left as published. Rerun without the two rows:")
            table(research.tests_table(corrected, "p (Holm)"))
            st.markdown(
                "No conclusion changes. H3 is unchanged apart from its permutation p-value, and it "
                "is still the only test that passes the Holm correction. The replication's price "
                "data has the same holiday row. Run once more without it, the replication gives "
                "+0.07 pp [−0.27, +0.42], n = 834, one-sided p 0.34 (published: +0.07 pp "
                "[−0.29, +0.43], n = 830, one-sided p 0.35). It is still not replicated, and the "
                "registered run below remains the result of record.")

st.header("Replication of H3 (GDELT headlines, pre-registered)")
if confirmatory is None or replication is None:
    st.info("No results yet: this section needs `results/v3_confirmatory.csv` and "
            "`results/v3_replication.json`.")
else:
    original = confirmatory[confirmatory["id"] == "H3"].iloc[0]
    h3 = replication["h3"]
    estimate, ci = research.estimate_and_ci(h3)
    st.warning(
        f"**Verdict: {h3['verdict']}.** On {h3['n']} events (the original had {original['n']}), "
        f"the gap between earnings beats and misses after negative news is {estimate}, with a "
        f"95% interval of {ci}. The original was {research.estimate_and_ci(original)[0]}.")
    st.markdown(
        "The rules for this test were added to the pre-registration before any return was joined "
        "to a GDELT headline. The sample is separate from the original headlines and was never "
        "merged with them. The scoring, the definition of a negative event, the earnings "
        "exclusion, the surprise terciles and the tests are the same as in the original H3. "
        "Only the headline source differs.\n\n"
        "Headlines from [The GDELT Project](https://www.gdeltproject.org/) "
        "(GDELT 2.0 Global Knowledge Graph).")
    table(research.replication_comparison(original, h3))

    st.subheader("Replication criterion")
    st.markdown("Fixed in advance. All three conditions had to hold.")
    table(research.criteria_table(h3))

    st.subheader("Sample")
    table(research.counts_table(replication["counts"]))

    st.subheader("Checks E1–E3 (exploratory, not part of the verdict)")
    st.markdown("Named in the pre-registration before the test was run.")
    table(research.checks_table(replication["exploratory"]))

with st.expander("Exploratory tests S1–S14"):
    exploratory = research.load_csv("v3_exploratory.csv")
    if exploratory is None:
        st.info("No results yet: `results/v3_exploratory.csv` is missing.")
    else:
        table(research.tests_table(exploratory, "p (Benjamini–Hochberg)")
              .drop(columns="p (permutation)"))
        st.caption(
            "Run on the original sample. Rows marked \"n too small\" had too few events and "
            "were not tested, as pre-registered. S11, S12 and S14 are regression coefficients, "
            "shown as estimated; the other estimates are returns in pp. The file holds no "
            "permutation p-values for these tests.")

with st.expander("Robustness variants of H1–H4"):
    robustness = research.load_csv("v3_robustness.csv")
    if robustness is None:
        st.info("No results yet: `results/v3_robustness.csv` is missing.")
    else:
        table(research.tests_table(robustness, "p (Holm)"))
        st.caption("Each variant reruns the four confirmatory tests on the original sample with "
                   "one choice changed. The pre-registration reports these as checks, not tests. "
                   "Rows marked \"n too small\" could not be tested, and p (Holm) is adjusted "
                   "only across the rows of a variant that were.")

st.header("How to read this")
st.markdown(
    "- **No reversion (H1, H2).** After negative news, days 2–5 show no measurable bounce-back. "
    "H2's slope points the other way from reversion, and it is not significant after the Holm "
    "correction.\n"
    "- **H3 did not replicate.** In the original sample it was the only result that survived "
    "the correction, and it was written up as a hypothesis to test again, not a finding. The "
    "pre-registered replication on a much larger sample found no such gap. The original H3 was "
    "most likely a small-sample result.\n"
    "- **A small effect is not ruled out.** FinBERT is only about 0.70 accurate on headlines "
    "like these, so some events counted as negative are not negative news. That pulls any real "
    "gap towards zero.\n"
    "- **The replication is only partly independent of the original.** It covers the same "
    "stocks and largely the same months, and uses the same price and earnings data. The "
    "headline source is different, so it is not an exact rerun.\n"
    "- **Exploratory tests are descriptive.** S14 uses the same data as H3, so it is not "
    "independent evidence.\n"
    "- **Nothing here is an established effect.**"
)
