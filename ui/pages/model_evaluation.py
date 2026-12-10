import pandas as pd
import streamlit as st

from ui import research


def number_columns(*names: str, fmt: str = "%.3f") -> dict:
    return {name: st.column_config.NumberColumn(format=fmt) for name in names}


st.set_page_config(page_title="FinPulse: Model Evaluation", layout="wide")
st.title("Model evaluation: FinBERT vs. baselines")

st.header("Financial PhraseBank")
data = research.load_json("model_eval.json")
if data is None:
    st.info("No results yet. Run `pip install -r requirements-dev.txt` and then "
            "`python -m finpulse evaluate`.")
else:
    st.markdown(f"Dataset: **{data['dataset']}**. Generated {data['generated_at']}.")
    st.warning(data["caveat"])

    df = pd.DataFrame(data["results"])
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config=number_columns("accuracy", "macro_f1", "weighted_f1"))
    for subset, g in df.groupby("subset", sort=False):
        st.subheader(f"Subset: {subset}")
        st.bar_chart(g.set_index("model")[["accuracy", "macro_f1"]], stack=False, height=280)

st.header("Indian headlines (unseen by every model)")
indian = research.load_json("model_eval_indian.json")
if indian is None:
    st.info("No results yet: `results/model_eval_indian.json` is missing.")
else:
    mix = ", ".join(f"{count} {label}" for label, count in indian["label_counts"].items())
    st.markdown(f"Dataset: **{indian['dataset']}**. Generated {indian['generated_at']}.\n\n"
                f"**{indian['n']}** labelled headlines: {mix}.")
    st.warning(indian["caveat"])
    st.dataframe(research.model_table(indian["results"]), hide_index=True, width="stretch",
                 column_config=number_columns("accuracy", "macro_f1"))
    st.caption("95% CIs are bootstrap intervals over headlines.")

    sens = indian.get("sensitivity")
    if sens:
        st.subheader("Label sensitivity")
        st.markdown(f"**{sens['swapped']}** of the {indian['n']} headlines were flagged as "
                    "borderline when the labels were reviewed, each with a plausible alternative "
                    "label. With all of them swapped to the alternative:")
        st.dataframe(research.model_table(sens["results"]), hide_index=True, width="stretch",
                     column_config=number_columns("accuracy", "macro_f1"))
        st.markdown("\n".join(f"- {line}" for line in research.ranking_lines(indian)))

st.header("Event-type tagger check")
tagger = research.load_json("event_tagger_eval.json")
if tagger is None:
    st.info("No results yet: `results/event_tagger_eval.json` is missing.")
else:
    threshold = tagger["threshold"]
    st.markdown(
        "The pre-registration requires the rule-based event-type tagger to agree with labelled "
        f"headlines at least {threshold:.0%} of the time before event-type results get p-values. "
        f"Checked on **{tagger['n']}** headlines from the project's database. The labels were "
        "drafted with an LLM and reviewed by the author.")
    c = st.columns(4)
    c[0].metric("Accuracy", f"{tagger['accuracy']:.2f}")
    c[1].metric("95% CI", research.fmt_ci(*tagger["accuracy_ci"], digits=2))
    c[2].metric("Macro F1", f"{tagger['macro_f1']:.2f}")
    c[3].metric(f"Pre-registered {threshold:.0%} threshold",
                "Met" if tagger["meets_threshold"] else "Not met")
    if tagger["meets_threshold"] and tagger["accuracy_ci"][0] < threshold:
        st.caption("The lower end of the confidence interval falls below the threshold.")
    st.dataframe(research.tagger_table(tagger["per_class"]), hide_index=True, width="stretch",
                 column_config=number_columns("precision", "recall", fmt="%.2f"))

    sens = tagger.get("sensitivity")
    if sens:
        st.markdown(
            f"**Label sensitivity.** With the {sens['swapped']} borderline labels swapped to their "
            f"alternatives, accuracy is {sens['accuracy']:.2f} "
            f"(95% CI {research.fmt_ci(*sens['accuracy_ci'], digits=2)}) and macro F1 is "
            f"{sens['macro_f1']:.2f}. The threshold is "
            f"{'met' if sens['meets_threshold'] else 'not met'} on these labels.")
