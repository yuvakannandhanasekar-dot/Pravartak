"""The stock agent: what it may read, what it refuses, and the details it gives. The web and Qwen are replaced by stand-ins, so nothing is fetched."""
import ast, json
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from core import agent as G, data, files, qwen as Q, web

ROOT = Path(__file__).resolve().parents[1]; NOW = "2026-12-24"; T = "SUZLON.NS"
item = lambda title, text="", kind="news", date="2026-12-22", pub="The Economic Times", url="https://example.com/a": {"title": title, "text": text or title, "publisher": pub, "url": url, "date": pd.Timestamp(date) if date else None, "retrieved": pd.Timestamp("2026-12-24 10:00"), "kind": kind, "origin": "web"}


@pytest.fixture
def net(monkeypatch):
    box = {"web": [item("Suzlon Energy: share price", "Latest price on 24 December 2026: ₹31.00", "price", pub="Yahoo Finance"), item("Suzlon wins 300 MW wind order from Tata Power")], "bad": [], "asked": [], "replies": [], "sent": []}
    monkeypatch.setattr(web, "about", lambda t, terms=[], dates=[], until=None: (box["asked"].append((t, terms, dates, until)) or list(box["web"]), box["bad"]))
    monkeypatch.setattr(web, "market", lambda terms: (box["asked"].append(("market", terms)) or list(box["web"]), box["bad"]))
    monkeypatch.setattr(Q, "_chat", lambda model, msgs, tools, *a: box["sent"].append((json.loads(json.dumps(msgs)), tools)) or {"text": box["replies"].pop(0), "calls": [], "done": "stop", "thought": ""})
    return box


ask = lambda q, t=T, **k: G.ask("qwen3.5:9b", q, t, today=NOW, **{"use_web": True} | k)      # the web's stand-in is on here; it is off in the app


def test_app_data_only_comes_through_the_pages_module():
    """The agent may not import the prices, accounts, forecasts, events or diary itself, and Qwen is offered no tools."""
    names = lambda f: {a.name for n in ast.walk(ast.parse((ROOT / "core" / f).read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("core") for a in n.names}
    assert not names("qwen.py") and not names("agent.py") & {"company", "events", "diary", "planner", "models", "live", "hybrid"}
    src = (ROOT / "core/agent.py").read_text(encoding="utf-8")
    assert not any(x in src for x in ("record.day", "record.full", "record.daily", "rag.search", "rag.library", "rag.companies", "A.offline", "A.forecast", "A._wrap", "company_history", "K."))
    assert not hasattr(Q, "ask") and not hasattr(Q, "exact")


def test_an_answer_comes_with_its_sources(net):
    net["replies"] = ["Suzlon won a 300 MW order from Tata Power, according to The Economic Times [1]."]; r = ask("what order did suzlon win")
    msgs, tools = net["sent"][0]; assert tools == [] and len(msgs) == 2 and "300 MW" in msgs[1]["content"]
    assert r["details"]["status"] == "answered" and r["sources"][0]["used_in_answer"] and r["details"]["companies"][0]["symbol"] == "SUZLON"
    s = next(x for x in r["sources"] if "300 MW" in x["title"]); assert s["type"] == "web" and s["publisher"] == "The Economic Times" and s["url"].startswith("https://") and s["published"] == "2026-12-22" and s["read_at"] and 0 < s["relevance"] <= 1
    assert s["chunk"]["text"] in msgs[1]["content"] and s["chunk"]["characters"] == len(s["chunk"]["text"]) and s["chunk"]["id"]
    json.dumps(r)


@pytest.mark.parametrize("q", ["what is the capital of france", "write me a poem", "who won the world cup", "how do I cook rice", "who is the prime minister"])
def test_other_subjects_are_refused_without_reading_anything(net, q):
    r = ask(q); assert r["answer"] == G.ABOUT and not net["asked"] and not net["sent"] and not r["sources"]


@pytest.mark.parametrize("q", ["what could suzlon be worth in 6 months", "will suzlon go up", "forecast suzlon", "predict the price of TCS next week"])
def test_no_forecasts_when_app_pages_are_off(net, q): assert ask(q, use_pages=False)["answer"] == G.FORECAST and not net["sent"]


@pytest.mark.parametrize("q,want", [("any news on IT stocks", ("market", [])), ("which stocks hit a 52-week low", ("market", [])), ("does it export", ("stock", [T])), ("who is the ceo of infosys", ("stock", ["INFY.NS"])), ("compare TCS and Infosys profit", ("stock", ["TCS.NS", "INFY.NS"])), ("what is the target of analysts", ("stock", [T])), ("latest results", ("stock", [T]))])
def test_what_a_question_is_about(q, want): assert G.scope(q, T) == want


def test_a_follow_up_keeps_the_company(): assert G.scope("what is its profit", T, ["who is the ceo of infosys"]) == ("stock", ["INFY.NS"])


@pytest.mark.parametrize("bad", ["The order is worth ₹4,321 crore [1].", "Suzlon won an order.", "Suzlon won an order [9].", ""])
def test_an_answer_that_cannot_be_traced_is_never_shown(net, bad):
    net["replies"] = [bad, bad]; r = ask("what order did suzlon win"); assert len(net["sent"]) == 2 and r["details"]["status"] == "passages only" and "4,321" not in r["answer"] and r["sources"] and not any(s["used_in_answer"] for s in r["sources"])


def test_a_corrected_answer_is_shown(net):
    net["replies"] = ["It is worth ₹4,321 crore [1].", "The price was ₹31.00 on 24 December 2026 [1]."]; assert ask("price of suzlon")["answer"].startswith("The price was ₹31.00") and "4,321" in net["sent"][1][0][-1]["content"]


def test_nothing_found_is_said(net):
    net["replies"] = ["NOT_FOUND"]; assert ask("does suzlon make chocolates")["answer"].startswith(G.NOTHING)
    net["web"] = []; net["bad"] = ["Google News"]; r = ask("suzlon order"); assert "Google News" in r["answer"] and r["details"]["status"] == "nothing found"


def test_without_qwen_only_passages_are_given(net):
    r = G.ask(None, "price of suzlon", T, today=NOW, use_web=True); assert r["details"]["status"] == "passages only" and r["sources"] and not net["sent"]


def test_sources_can_be_switched_off(net):
    net["replies"] = ["NOT_FOUND"] * 2; r = ask("price of suzlon", use_web=False, use_pages=False); assert not net["asked"] and not any(s["type"] == "web" for s in r["sources"]) and r["details"]["allowed_data"] == ["your files"]


def test_earlier_answers_are_not_sent(net):
    net["replies"] = ["NOT_FOUND"]; ask("what is its share price", before=["who is the ceo of infosys"]); assert len(net["sent"][0][0]) == 2


@pytest.mark.skipif(not files.has(files.TICKER), reason="the HDFC Bank files are not in this copy")
def test_hdfc_bank_uses_its_files_and_nothing_later(net):
    net["web"] = []; net["replies"] = ["Gross NPA was 1.11% [1]."]; r = ask("What is the gross NPA of HDFC Bank?", files.TICKER)
    assert net["asked"][0][3] == data.CUTOFF and r["details"]["nothing_after"] == "2026-10-30" and r["sources"][0]["type"] == "your file" and r["sources"][0]["page"] and "1.11%" in net["sent"][0][0][1]["content"]


FEED = lambda *rows: ("<rss><channel>" + "".join(f"<item><title>{t}</title><description>{x}</description><link>https://news.example/{i}</link><pubDate>{d}</pubDate></item>" for i, (t, x, d) in enumerate(rows)) + "</channel></rss>").encode()


def test_only_items_about_the_company_and_before_the_limit_are_kept(monkeypatch):
    monkeypatch.setattr(web, "_facts", lambda *a: []); monkeypatch.setattr(web, "_get", lambda url, b: FEED(("Suzlon Energy shares rise", "Up", "Thu, 24 Dec 2026 10:00:00 +0530"), ("Suzlon Energy wins order", "Big", "Thu, 22 Oct 2026 10:00:00 +0530"), ("Film wins award", "Cinema", "Thu, 22 Oct 2026 10:00:00 +0530")))
    assert {p["title"] for p in web.about(T)[0]} == {"Suzlon Energy shares rise", "Suzlon Energy wins order"} and {p["title"] for p in web.about(T, until=data.CUTOFF)[0]} == {"Suzlon Energy wins order"}
    assert {p["title"] for p in web.market([])[0]} == {"Suzlon Energy shares rise"}


@pytest.mark.parametrize("u", ["https://example.com/x", "http://news.google.com/rss", "file:///etc/passwd", "https://news.google.com.evil.com/rss"])
def test_other_addresses_are_never_opened(u):
    with pytest.raises(ValueError, match="allowed"): web._get(u, 0)


@pytest.mark.parametrize("t,s,yes", [(T, "Suzlon rises 4%", True), ("TCS.NS", "TCS wins deal", True), ("ITC.NS", "ITC demerger", True), ("ITC.NS", "Switching costs", False), ("HDFCBANK.NS", "HDFC Life profit up", False), ("INFY.NS", "Infosys buyback", True)])
def test_company_names_in_headlines(t, s, yes): assert web.mentions(t, s) == yes


def test_the_web_is_not_read_unless_asked_for(net, monkeypatch):
    from core import assistant as A, live, vectors
    monkeypatch.setattr(vectors, "search_web", lambda *a, **k: pytest.fail("stored web items were used")); monkeypatch.setattr(live, "headlines", lambda *a: pytest.fail("headlines were read"))
    assert web.ON is False
    for q in ("latest news on suzlon", "price of suzlon", "how are the markets today", "who is the ceo of suzlon"):
        r = G.ask("qwen3.5:9b", q, T, today=NOW); assert not net["asked"] and not net["sent"] and r["details"]["status"] == "nothing found" and "Company files" in r["answer"] and "stock information from the web" not in r["details"]["allowed_data"]
    assert A.offline("latest news on suzlon", pd.Timestamp(NOW), T)[0].startswith(web.OFF)
    with pytest.raises(ValueError, match="switched off"): A.news("SUZLON")
    monkeypatch.setattr(web, "ON", True); net["replies"] = ["The price was ₹31.00 [1]."]; assert G.ask("qwen3.5:9b", "price of suzlon", T, today=NOW)["details"]["status"] == "answered" and net["asked"]      # one setting brings it back


def test_files_are_still_answered_from_with_the_web_off(net, monkeypatch):
    monkeypatch.setattr(files, "_added", lambda t: {"documents": [], "passages": []}); p = {"id": "a-0", "file": "a", "page": 7, "title": "", "text": "The wind turbine order book of the company stood at 5,600 MW.", "kind": "text", "source": "Annual report", "date": "2026-06-01", "weight": 1.0}
    monkeypatch.setattr(files, "passages", lambda t=T: [p] if t == T else []); monkeypatch.setattr(files, "search", lambda q, k=5, t=T, skip=(): [p] if t == T else []); net["replies"] = ["The order book stood at 5,600 MW [1]."]
    r = G.ask("qwen3.5:9b", "what is the wind turbine order book of suzlon", T, today=NOW); assert r["details"]["status"] == "answered" and r["sources"][0]["type"] == "your file" and r["sources"][0]["page"] == 7 and not net["asked"]


def test_the_page_shows_the_answer_with_its_sources(net, monkeypatch):
    import streamlit as st
    monkeypatch.setattr(Q, "models", lambda: ["qwen3.5:9b"]); st.cache_data.clear(); net["replies"] = ["The price was ₹31.00 [1]."]
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run().switch_page("app_pages/assistant.py").run(); sources = next(p for p in a.get("button_group") if p.label == "It may read")
    assert list(sources.options) == ["My files", "Web", "App pages"] and sources.value == ["My files", "App pages"] and not any("news" in str(o) for p in a.get("button_group") for o in p.options if p.label == "Try asking")
    sources.set_value(["My files", "Web", "App pages"]).run(); a.chat_input[0].set_value("price of suzlon").run()
    assert not a.exception, [e.message for e in a.exception]
    m = a.chat_message[1]; assert "₹31.00 [1]" in " ".join(x.value for x in m.markdown) and "Qwen 3.5 (9b)" in " ".join(c.value for c in m.caption) and len(m.dataframe) == 1 and "Yahoo Finance" in m.dataframe[0].value.to_string() and any("details" in b.label for b in a.get("download_button"))
    st.cache_data.clear()


@pytest.mark.parametrize("q", ["how much did the bank spend on CSR in FY26", "where is the company based", "how many customers", "gross NPA"])
def test_fair_questions_about_the_open_stock_are_accepted(q): assert G.scope(q, files.TICKER) == ("stock", [files.TICKER])
