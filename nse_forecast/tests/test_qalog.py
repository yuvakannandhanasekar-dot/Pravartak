"""The question log: what is saved for each answer, and that the file stays safe and complete."""
import csv, io, time
from pathlib import Path
import pandas as pd, pytest
from streamlit.testing.v1 import AppTest
from core import agent as G, files, machine, qalog as L, qwen as Q, trace, web
from test_qwen import END, ollama, say      # the fake Ollama server

NOW, T, ROOT = "2026-12-24", "SUZLON.NS", Path(__file__).resolve().parents[1]
AT = pd.Timestamp("2026-12-24 10:11:12", tz="Asia/Kolkata")
read = lambda raw: list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
get = lambda R, s, i: [r["value"] for r in R if r["section"] == s and r["item"] == i]


@pytest.fixture
def report(monkeypatch):
    p = {"id": "a-0", "file": "a", "page": 7, "title": "", "text": "The wind turbine order book of the company stood at 5,600 MW.", "kind": "text", "source": "Annual report", "date": "2026-06-01", "weight": 1.0}
    monkeypatch.setattr(files, "passages", lambda t=T: [p] if t == T else []); monkeypatch.setattr(files, "search", lambda q, k=5, t=T, skip=(): [p] if t == T else [])


def answered(q, model="qwen3.5:9b", **k):
    with machine.Watch() as w, trace.recording() as t: got = G.ask(model, q, T, today=NOW, **k)
    return L.rows(q, got["answer"], AT, t, w, engine="Stock agent", got=got, model=model, selected=T, before=["how is it doing"], steps=["Searching"])


def test_a_rag_answer_is_recorded_in_full(ollama, report):
    ollama["replies"] = [say("It stood at 9,999 MW [1].") + [END], say("The order book stood at 5,600 MW [1].") + [END | {"prompt_eval_count": 812, "eval_count": 20, "eval_duration": 500_000_000, "total_duration": 900_000_000}]]
    q = "what is the wind turbine order book of suzlon"; R = answered(q)
    assert get(R, "Summary", "RAG pipeline used") == ["Yes"] and get(R, "Summary", "Answer") == ["The order book stood at 5,600 MW [1]."] and get(R, "Summary", "Sources cited") == ["Annual report, page 7"]
    assert get(R, "Source", "Chunk text")[0].startswith("The wind turbine order book") and get(R, "Source", "Page") == ["7"] and get(R, "Source", "Cited in the answer") == ["Yes"]
    assert get(R, "Language model", "Tokens read") == ["812"] and get(R, "Language model", "Writing speed") == ["40.0"] and get(R, "Language model", "Tokens written in all replies") == ["20"] and [r["number"] for r in R if r["item"] == "Why it stopped"] == ["1", "2"] and q in get(R, "Language model", "Question and passages it was given")[0]
    assert "9,999" in get(R, "Work done", "Qwen wrote an answer")[0] and "9,999" in get(R, "Work done", "Checked the figures and source numbers")[0]      # the rejected draft and why
    assert {"Summary", "Question", "Conversation memory", "Stock", "Answer", "Work done", "Execution time", "RAG pipeline", "Source", "Language model", "Memory", "Hardware", "Software", "Record"} <= {r["section"] for r in R}
    assert all(set(r) == set(L.COLUMNS) and r["stock"] == "SUZLON" and r["question"] == q for r in R) and len({r["answer_id"] for r in R}) == 1 and get(R, "Record", "Rows for this question") == [str(len(R))] and len(R) > 100


def test_step_times_add_up_without_counting_a_step_twice(ollama, report):
    ollama["replies"] = [say("The order book stood at 5,600 MW [1].") + [END]]; R = answered("what is the wind turbine order book of suzlon"); inner = {r["number"] for r in R if r["section"] == "Work done" and r["item"].endswith(": part of")}
    E = [r for r in R if r["section"] == "Execution time"]; assert inner and sum(float(r["value"]) for r in E if r["number"] not in inner and r["item"] != "Whole answer") == pytest.approx(float(get(R, "Execution time", "Whole answer")[0]), abs=.02)


def test_rag_is_not_claimed_when_it_did_not_run(ollama, report):
    assert get(answered("what is the wind turbine order book of suzlon", None), "Summary", "RAG pipeline used") == ["Search only"]
    R = answered("how do I cook rice"); assert get(R, "Summary", "RAG pipeline used") == ["No"] and not get(R, "Language model", "Model") and get(R, "Summary", "Result") == ["out of scope"]
    ollama["replies"] = [say("NOT_FOUND") + [END]]; assert get(answered("How accurate are the forecasts?", use_files=False), "Summary", "RAG pipeline used") == ["No"]      # an app page's figures


def test_the_file_keeps_every_answer_and_can_be_cut_to_one_stock(ollama, report):
    a, b = answered("what is the wind turbine order book of suzlon", None), answered("how do I cook rice"); assert L.save(a) and L.save(b)
    raw = L.download(); assert raw.startswith(b"\xef\xbb\xbf") and raw.count(b"\xef\xbb\xbf") == 1 and raw.count(b"answer_id,asked_at") == 1 and len(read(raw)) == len(a) + len(b)
    one = read(L.download("SUZLON")); assert len(one) == len(a) and {r["answer_id"] for r in one} == {a[0]["answer_id"]} and read(L.download("SUZ")) == []


def test_rows_wait_while_a_spreadsheet_holds_the_file(ollama, monkeypatch):
    import builtins
    a, b, c = (answered("how do I cook rice") for _ in range(3)); assert L.save(a); real = builtins.open
    def held(f, mode="r", *x, **k):
        if str(f).endswith("assistant_log.csv") and "a" in mode: raise PermissionError
        return real(f, mode, *x, **k)
    with monkeypatch.context() as m:
        m.setattr(builtins, "open", held); assert L.save(b) is False and len(read(L.download())) == len(a) + len(b)
    assert L.save(c) and not L._waiting().exists() and list(dict.fromkeys(r["answer_id"] for r in read(L.download()))) == [x[0]["answer_id"] for x in (a, b, c)]


@pytest.mark.parametrize("s,safe", [("=1+1", "'=1+1"), ("@SUM(A1)", "'@SUM(A1)"), ("- a point", "'- a point"), ("-12.5", "-12.5"), ("+1,200", "+1,200"), ("₹5", "₹5"), ("", "")])
def test_text_cannot_run_as_a_formula(s, safe): assert L._safe(s) == safe


def test_long_text_is_split_so_a_spreadsheet_keeps_all_of_it(report):
    with machine.Watch() as w, trace.recording() as t: pass
    x = "abcdefghij" * 7000; R = [r for r in L.rows("q", x, AT, t, w, engine="App data") if r["section"] == "Summary" and r["item"].startswith("Answer (")]; assert len(R) == 3 and "".join(r["value"] for r in R) == x


def test_nothing_that_names_the_user_or_computer_is_recorded(monkeypatch):
    import getpass, socket
    text = " ".join(str(v) for _, v, _ in machine.hardware() + machine.software()).lower(); assert getpass.getuser().lower() not in text and socket.gethostname().lower() not in text


def test_timing_does_nothing_outside_a_recording():
    with trace.step("x") as s: s["note"] = "y"
    trace.fact("a", "b", 1)
    with trace.recording() as t: pass
    assert not t.steps and not t.facts


def test_the_page_saves_and_shows_the_record(monkeypatch, report):
    import streamlit as st
    monkeypatch.setattr(Q, "models", lambda: []); monkeypatch.setattr(web, "about", lambda *a, **k: ([], [])); st.cache_data.clear()
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run().switch_page("app_pages/assistant.py").run(); assert not a.exception and L.size() == 0
    a.chat_input[0].set_value("what is the wind turbine order book of suzlon").run(); assert not a.exception, [e.message for e in a.exception]
    m = a.chat_message[1]; assert "RAG pipeline: Search only" in " ".join(c.value for c in m.caption) and any(e.label.startswith("Full record") for e in m.expander) and {"Download this answer (CSV)", "All answers (CSV)"} <= {b.label for b in m.get("download_button")}; saved = read(L.download()); assert {r["stock"] for r in saved} == {"SUZLON"}
    box = next(s for s in a.selectbox if s.label == "Section"); assert {"Memory", "Hardware", "Software", "Execution time"} <= set(box.options); box.set_value("Memory").run(); assert not a.exception and set(a.chat_message[1].dataframe[1].value["Section"]) == {"Memory"}
    next(p for p in a.get("button_group") if p.label == "Who answers").set_value("App data").run(); a.chat_input[0].set_value("How do the models work?").run(); assert not a.exception, [e.message for e in a.exception]
    R = [r for r in read(L.download()) if r["question"] == "How do the models work?"]; assert get(R, "Summary", "RAG pipeline used") == ["No"] and get(R, "Summary", "Answered by") == ["App data (rules, no AI model)"] and len(R) > 40; st.cache_data.clear()
