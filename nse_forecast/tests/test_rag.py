"""The searchable library of every stock, and the search across all companies."""
import json
import pandas as pd
import pytest
from core import assistant as A, company as C, data, files, knowledge as K, qwen as Q, rag, service as S
from tests.test_company import NOW

pytestmark = pytest.mark.skipif(not C.has("INFY.NS"), reason="company data has not been downloaded")


@pytest.fixture(autouse=True, scope="module")
def own_index(tmp_path_factory):
    m = pytest.MonkeyPatch(); m.setattr(rag, "STORE", rag.STORE if rag.STORE.exists() else tmp_path_factory.mktemp("s") / "w.json"); yield; m.undo()


def test_a_sample_of_all_stocks_has_a_library():
    for t in S.modelled().index[::60]:
        L = rag.library(t); assert len(L) >= 5 and all(p["text"].strip() and p["source"] for p in L), t
        assert "nan" not in " ".join(p["text"] for p in L).lower().split() and "NaT" not in str(L), t


@pytest.mark.parametrize("q,want,most", [("which companies make solar panels", {"WAAREEENER", "WEBELSOLAR"}, 80), ("who makes wind turbines", {"SUZLON", "INOXWIND"}, 40), ("which stocks deal with electric buses", {"OLECTRA", "JBMA"}, 20), ("who makes fevicol", {"PIDILITIND"}, 2), ("which companies make tyres", {"MRF", "APOLLOTYRE", "CEATLTD"}, 90), ("companies that run hospitals", {"APOLLOHOSP"}, 120)])
def test_companies_are_found_by_what_they_do(q, want, most):
    assert rag.market(q); r = rag.companies(q); assert want <= {x["symbol"][:-3] for x in r["matches"]} and r["companies_found"] <= most
    a = A.offline(q, NOW, "TCS.NS")[0]; assert "match" in a and "not a list of stocks to buy" in a and data.companies().Name[f"{min(want)}.NS"] in a


@pytest.mark.parametrize("q", ["which stocks are most volatile", "which companies does the app cover", "what stocks should I buy", "which model is best", "which bank has the highest profit", "what does Infosys do", "who runs TCS", "which companies will rise", "what is GBM"])
def test_other_questions_are_not_company_searches(q): assert not rag.market(q)


def test_nothing_matching_is_said_plainly():
    assert rag.companies("which companies make zorblatts") is None and A.search_companies("zorblatts")["companies_found"] == 0


@pytest.mark.parametrize("t,q,rx", [("SUZLON.NS", "does suzlon export", "internationally"), ("TITAN.NS", "does titan sell watches", "watches"), ("INFY.NS", "what did infosys do in the covid lockdown", "lockdown"), ("3MINDIA.NS", "does 3m sell stain protection", "stain")])
def test_one_stock_is_searched(t, q, rx): assert any(rx in p["text"].lower() for p in rag.search(q, t))


def test_basic_mode_shows_the_record_or_says_there_is_none():
    assert "internationally" in A.offline("does suzlon export", NOW, "SUZLON.NS")[0] and "say nothing about that" in A.offline("does suzlon make chocolates", NOW, "SUZLON.NS")[0]


def test_words_of_the_company_name_do_not_count(): assert rag.terms("does suzlon energy export", "SUZLON.NS") == ["export"] and not rag.search("suzlon energy", "SUZLON.NS")


def test_nothing_later_than_the_cutoff():
    for t in ("HDFCBANK.NS", "INFY.NS", "SUZLON.NS"):
        text = " ".join(p["text"] for p in rag.library(t) if p["title"] not in ("People", "Ownership")); assert "November 2026" not in text and "December 2026" not in text
    if files.has(files.TICKER): assert not {"People", "Ownership"} & {p["title"] for p in rag.library(files.TICKER)}


def test_qwen_is_given_what_was_found(monkeypatch):
    got = []; monkeypatch.setattr(Q, "_chat", lambda model, msgs, *a: got.append(msgs[-1]["content"]) or {"calls": [], "text": "Here is what was found.", "done": "stop", "thought": ""})
    ask = lambda q, sel: Q.ask("m", [{"role": "user", "content": f"{q}\n(Stock selected in the app: {data.companies().Name[sel]}, {sel})"}], "24 December 2026")
    ask("which companies make solar panels", "HDFCBANK.NS"); assert "WAAREEENER" in got[-1]
    ask("does suzlon export", "SUZLON.NS"); assert "internationally" in got[-1]


def test_the_tool_and_the_explanation():
    assert any(t.name == "search_companies" for t in A._wrap()) and "WAAREEENER" in json.dumps(A.search_companies("solar panel"))
    assert "best_matching_records" in C.lookup("INFY.NS", "covid lockdown") and "every stock" in K.answer("where is rag used", None)


def test_places_mean_the_head_office():
    r = rag.companies("companies that run hospitals in south india"); assert "place" in r and "APOLLOHOSP" in str(r) and "IRCON" not in str(r)
    r = rag.companies("which companies in Chennai make tyres"); assert "MRF" in str(r) and "CEATLTD" not in str(r)


def test_it_means_the_open_stock():
    assert "internationally" in A.offline("does it export", NOW, "SUZLON.NS")[0] and A._about("does it beat Infosys", "SUZLON.NS")[0] == "INFY.NS"


@pytest.mark.parametrize("q", ["suzlon 30 june 2027", "will suzlon go up", "suzlon price in march"])
def test_forecast_questions_still_get_a_forecast(q): assert "80% range" in A.offline(q, NOW, "SUZLON.NS")[0]
