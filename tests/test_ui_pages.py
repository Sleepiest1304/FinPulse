import socket

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from finpulse.config import ROOT


@pytest.fixture(autouse=True)
def no_sleep():
    """Replaces conftest's fixture: AppTest waits for the script thread with time.sleep,
    and a no-op sleep turns that wait into a busy loop that starves the script."""


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """These pages only read committed files; any connection attempt fails the test."""
    def refuse(*args, **kwargs):
        raise AssertionError("the page tried to use the network")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def run(page: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / "ui" / "pages" / page), default_timeout=30).run()
    assert not at.exception
    return at


def text(at: AppTest) -> str:
    kinds = (at.title, at.header, at.subheader, at.markdown, at.caption, at.warning, at.info)
    return "\n".join(el.value for kind in kinds for el in kind)


def test_model_evaluation_page_shows_all_three_sections():
    at = run("model_evaluation.py")
    shown = text(at)
    for heading in ("Financial PhraseBank", "Indian headlines (unseen by every model)",
                    "Event-type tagger check"):
        assert heading in shown
    assert "drafted with an LLM and reviewed" in shown
    assert "ranking changed" in shown and "ranking unchanged" in shown
    assert not at.info
    assert len(at.dataframe) == 4       # PhraseBank, Indian, label-sensitivity rerun, tagger
    assert [m.value for m in at.metric][-1] == "Met"


def test_research_page_shows_the_verdict_and_every_table():
    at = run("research.py")
    shown = text(at)
    assert "Verdict: not replicated." in at.warning[0].value
    assert "pre-registered event study" in shown
    assert "docs/v3-preregistration.md" in shown
    assert "It is not advice and it makes no forecasts." in shown
    assert "exploratory, not part of the verdict" in shown
    assert "Nothing here is an established effect." in shown
    assert not at.info
    # confirmatory, its erratum rerun, comparison, criteria, counts, E1-E3, S1-S14, robustness
    assert len(at.dataframe) == 8
    confirmatory = at.dataframe[0].value.set_index("Test")
    assert confirmatory.loc["H3", "Estimate"] == "+2.27 pp"
    assert confirmatory.loc["H2", "Estimate"] == "+0.48"
    corrected = at.dataframe[1].value.set_index("Test")
    assert corrected.loc["H3", "Estimate"] == "+2.27 pp" and corrected.loc["H1", "n"] == 53
    assert "left as published" in shown


@pytest.mark.parametrize("page, sections", [("model_evaluation.py", 3), ("research.py", 4)])
def test_pages_carry_on_when_results_are_missing(page, sections, tmp_path, monkeypatch):
    monkeypatch.setattr("ui.research.RESULTS_DIR", tmp_path)
    at = run(page)
    assert len(at.info) == sections
    assert not at.dataframe
