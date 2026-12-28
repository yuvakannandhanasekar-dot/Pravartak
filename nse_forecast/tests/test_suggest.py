"""The questions offered after an answer: they fit, are not repeated, and can really be answered."""
import pandas as pd
import pytest
from core import agent as G, assistant as A, data, pages, suggest as S

ALL = ["My files", "Web", "App pages"]; NOW = pd.Timestamp("2026-12-28")


@pytest.mark.parametrize("q,want", [("What could SUZLON be worth in 6 months?", "profit"), ("If I buy 100 shares and sell in 3 months, what is my profit?", "best day"), ("What does my diary say?", "accurate"), ("any news", "results"), ("Who is the CEO", "results"), ("what problems hit it", "crude")])
def test_the_first_suggestion_fits(q, want): assert want in S.after(q, "SUZLON", reads=ALL)[0]


def test_nothing_is_offered_twice():
    asked = []
    for _ in range(20):
        L = S.after(asked[-1] if asked else "latest news", "TCS", asked, ALL, True); assert len(L) == len(set(L)) and not set(L) & set(asked)
        if not L: break
        assert len(L) <= 4; asked.append(L[0])
    assert len(asked) == len(S.NEEDS)      # every one comes up in the end, and then it stops


@pytest.mark.parametrize("reads", [["App pages"], ["Web"], ["My files"], ALL])
def test_only_allowed_sources_are_needed(reads):
    for q in ("latest news", "what is it worth in 6 months", "my diary"):
        L = S.after(q, "TCS", reads=reads, own_files=True); need = lambda k, v: v in reads or k in (S.RESULTS, S.TARGETS) and "My files" in reads; assert L and all(any(need(k, v) for k, v in S.NEEDS.items() if k.format(s="TCS") == x) for x in L)      # the user's reports also give results and targets
    assert S.after("latest news", "TCS", reads=["My files"]) == []      # no files, nothing to offer


@pytest.mark.parametrize("t", ["SUZLON.NS", "HDFCBANK.NS", "M&M.NS", "IDEA.NS", "BAJAJ-AUTO.NS", "ITC.NS", "20MICRONS.NS", "ACE.NS", "IRCTC.NS"])
def test_the_agent_accepts_every_suggestion(t):
    assert t in data.companies().index
    for x, need in S.NEEDS.items():
        q = x.format(s=t[:-3]); full, wanted, named = G.app_pages(q, t, [], NOW)
        if "{s}" in x: assert t in (named or G.scope(q, t)[1]), q
        if need == "App pages": assert wanted, q
        else: assert G.scope(q, t) == ("stock", [t]) and not wanted, q


def test_app_pages_have_an_answer_ready():
    for x, need in S.NEEDS.items():
        if need == "App pages": q = x.format(s="SUZLON"); full, wanted, named = G.app_pages(q, "SUZLON.NS", [], NOW); assert pages.find(full, wanted, named, "SUZLON.NS", NOW, False), q


def test_the_basic_mode_can_answer_its_suggestions():
    for x in S.BASIC: a, _ = A.offline(x.format(s="SUZLON"), NOW, "SUZLON.NS"); assert len(a) > 80 and "don't have an answer" not in a.lower() and "not sure" not in a.lower(), (x, a[:200])


def test_the_page_offers_new_questions_after_every_answer(monkeypatch):
    import streamlit as st
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from core import qwen, web
    monkeypatch.setattr(qwen, "models", lambda: []); monkeypatch.setattr(web, "about", lambda *a, **k: ([], [])); st.cache_data.clear()      # without Qwen the passages are shown, which is an answer too
    a = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run().switch_page("app_pages/assistant.py").run()
    a.chat_input[0].set_value("What could TCS be worth in 6 months?").run(); find = lambda: [p for p in a.get("button_group") if p.label == "You could ask next"]
    assert not a.exception and len(find()) == 1; one = list(find()[0].options); assert len(one) == 4 and all("TCS" in x or "{" not in x for x in one) and any("TCS" in x for x in one)
    find()[0].set_value(one[0]).run(); assert not a.exception, [e.message for e in a.exception]
    assert [m for m in a.session_state.messages if m["role"] == "user"][-1]["content"] == one[0] and len(a.session_state.messages) == 4
    two = list(find()[0].options); assert len(find()) == 1 and two and one[0] not in two; st.cache_data.clear()
