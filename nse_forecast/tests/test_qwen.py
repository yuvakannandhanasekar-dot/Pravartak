"""Runs the Qwen loop against a fake Ollama server on this computer: nothing is installed or downloaded."""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import pandas as pd, pytest
from streamlit.testing.v1 import AppTest
from core import qwen as Q

NOW = pd.Timestamp("2026-12-23")
call = lambda n, **a: {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": n, "arguments": a}}]}}
say = lambda *parts: [{"message": {"role": "assistant", "content": p}} for p in parts]
END = {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"}


@pytest.fixture
def ollama(monkeypatch):
    box = {"replies": [], "seen": []}

    class H(BaseHTTPRequestHandler):
        def send(self, raw, code=200):
            self.send_response(code); self.send_header("content-length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

        def do_GET(self):
            self.send(json.dumps({"models": [{"name": "qwen3.5:4b", "size": 3}, {"name": "llama3:8b", "size": 9}, {"name": "qwen3.5:9b", "size": 6}]}).encode())

        def do_POST(self):
            box["seen"].append(json.loads(self.rfile.read(int(self.headers["content-length"])))); r = box["replies"].pop(0)
            self.send(b'{"error":"out of memory"}', 500) if r == "fail" else self.send("\n".join(json.dumps(x) for x in r).encode())

        def log_message(self, *a): pass

    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(Q, "BASE", f"http://127.0.0.1:{srv.server_port}")
    yield box
    srv.shutdown()


def ask(q="Tell me about Yes Bank", **k):
    return Q.ask("qwen3.5:9b", [{"role": "user", "content": q}], "2026-12-23", **k)


def test_only_qwen_versions_are_offered_largest_first(ollama):
    assert Q.models() == ["qwen3.5:9b", "qwen3.5:4b"]


def test_not_running(monkeypatch):
    monkeypatch.setattr(Q, "BASE", "http://127.0.0.1:9"); assert Q.models() == []
    with pytest.raises(Q.QwenError): ask()


def test_tool_loop_uses_real_data_and_streams(ollama):
    ollama["replies"] = [[call("problem_history", symbol="YESBANK", year=2020), call("daily_record", symbol="YESBANK"), call("made_up"), END], [*say("It was put under ", "a moratorium."), END]]
    steps, text = [], []
    assert ask(on_step=lambda n, a: steps.append(n), on_text=text.append) == "It was put under a moratorium."
    assert steps == ["problem_history", "daily_record"] and text == ["It was put under ", "It was put under a moratorium."]
    a, b = ollama["seen"]; tools = [m for m in b["messages"] if m["role"] == "tool"]
    assert len(a["tools"]) == 17 and a["think"] is False and a["messages"][0]["role"] == "system"
    assert "moratorium" in tools[0]["content"].lower() and "error" in tools[1]["content"] and "no tool called" in tools[2]["content"]


def test_unusable_reply_is_retried_then_given_up(ollama):
    ollama["replies"] = [[*say("<tool_call>{}</tool_call>"), END], [*say("Fine."), END]]; assert ask() == "Fine."
    ollama["replies"] = [[END], [END]]
    with pytest.raises(Q.QwenError): ask()


def test_endless_tool_calls_and_broken_replies_stop(ollama):
    ollama["replies"] = [[call("find_stock", query="infosys"), END]] * Q.ROUNDS
    with pytest.raises(Q.QwenError): ask()
    for bad in ("fail", say("half an ans"), [{"error": "crashed"}]):
        ollama["replies"] = [bad]
        with pytest.raises(Q.QwenError): ask()


def test_plain_lookups_skip_the_model():
    a, t = Q.exact("score sheet of reliance on 12 march 2026", NOW, None); assert "1,392.20" in a and t == "RELIANCE.NS"
    assert Q.exact("why did reliance move on 12 march 2026", NOW, None) is None and Q.exact("what will infosys be worth in 6 months", NOW, None) is None


def page():
    a = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    import streamlit as st; st.cache_data.clear()
    return a.switch_page("app_pages/assistant.py").run()


def test_page_answers_with_qwen_and_falls_back(ollama):
    ollama["replies"] = [[call("company_history", symbol="INFY"), END], [*say("Infosys has a long record."), END], "fail"]
    a = page(); a.chat_input[0].set_value("Is Infosys an old company?").run()
    assert not a.exception and a.chat_message[1].markdown[-1].value == "Infosys has a long record." and "Qwen 3.5 (9b)" in " ".join(c.value for c in a.caption)
    a.chat_input[0].set_value("What problems hit Infosys in 2019?").run()
    v = a.chat_message[3].markdown[-1].value; assert not a.exception and "basic answer" in v and "whistleblower" in v.lower()


def test_long_price_lists_become_a_summary(ollama):
    ollama["replies"] = [[call("daily_prices", symbol="INFY", start_date="2020-01-01", end_date="2020-12-31"), call("daily_prices", symbol="INFY", start_date="2020-03-02", end_date="2020-03-06"), END], [*say("ok"), END]]
    ask(); a, b = [json.loads(m["content"]) for m in ollama["seen"][1]["messages"] if m["role"] == "tool"]
    assert a["change_pct"] == pytest.approx(71.76, abs=.01) and "rows" not in a and len(b["rows"]) == 5


def test_slow_answers_are_cut_off(ollama, monkeypatch):
    monkeypatch.setattr(Q, "LIMIT", -1); ollama["replies"] = [[*say("slow"), END]]
    with pytest.raises(Q.QwenError, match="too long"): ask()


def test_period_lists_known_events():
    from core import record
    r = record.period("INFY.NS", "2019-10-01", "2019-10-31"); assert any("whistleblower" in e["title"].lower() for e in r["events"]) and r["biggest_fall"] < -15
    assert "whistleblower" in record.period_text(r, "Infosys").lower()


def test_tools_state_direction_and_volatility():
    from core import assistant as A
    assert A.daily_record("RELIANCE", "2026-03-04")["direction"] == "fell"
    m = A.find_stock("ITC")["matches"][0]; assert m["symbol"] == "ITC.NS" and 5 < m["yearly_volatility_pct"] < 60 and m["prices_since"].startswith("1996")


@pytest.mark.parametrize("q,title", [("Why did Infosys fall in October 2019?", "whistleblower"), ("why did yes bank crash on 6 march 2020", "moratorium"), ("What was the reason Infosys fell in 2019?", "whistleblower"), ("why did reliance fall on 12 march 2026", None)])
def test_causes_are_looked_up_before_the_model_answers(ollama, q, title):
    ollama["replies"] = [[*say("ok"), END]]; steps = []; ask(q, on_step=lambda n, a: steps.append(n))
    sent = ollama["seen"][0]["messages"][-1]["content"].lower(); assert steps == ["daily_record"]
    assert title in sent if title else "cause is not recorded" in sent


def test_thinking_is_sent_kept_between_lookups_and_hidden(ollama):
    ollama["replies"] = [[{"message": {"role": "assistant", "content": "", "thinking": "I need the symbol."}}, call("find_stock", query="infosys"), END], [{"message": {"content": "", "thinking": "Done."}}, *say("INFY."), END]]
    text = []; assert ask(think=True, on_text=text.append) == "INFY." and text == []
    a, b = ollama["seen"]; assert a["think"] is True and a["options"]["num_predict"] == 3000 and b["messages"][-2]["thinking"] == "I need the symbol."


def test_page_switch_turns_thinking_on(ollama):
    ollama["replies"] = [[*say("One."), END], [*say("Two."), END]]
    a = page(); a.chat_input[0].set_value("Is Infosys an old company?").run(); a.toggle(key="qwen_think").set_value(True).run(); a.chat_input[0].set_value("Is it large?").run()
    assert not a.exception and [x["think"] for x in ollama["seen"]] == [False, True] and "thinking longer" in " ".join(c.value for c in a.caption)


@pytest.mark.parametrize("q", ["Out of 2019, 2020 and 2021, in which year did Reliance beat the Nifty 50 by the most?", "Which fell most on 23 March 2020: HDFC Bank, ICICI Bank or SBI?", "How many times bigger was the 2020 gain of Infosys than that of TCS?",
    "If I had put 100000 into ITC just before 2023 began, what would it have been worth at the end of 2023?", "On 30 October 2026, how far below its highest ever price was Infosys, in percent?", "infosys and tcs in 2020", "infosys on 12 march 2020 and tcs on 13 march 2020", "how many days did infosys fall in march 2020"])
def test_questions_needing_reasoning_reach_qwen(q):
    assert Q.exact(q, NOW, "HDFCBANK.NS") is None


@pytest.mark.parametrize("q,want", [("By what percentage did Yes Bank fall from the end of 2018 to the end of 2020?", "-90.18%"), ("infosys from 2018 to 2020", "01 January 2018 to 31 December 2020"), ("infosys in 2020", "+71.76%"), ("closing price of itc on 5 may 2022", "05 May 2022"), ("full history of infosys", "full history")])
def test_plain_lookups_cover_the_whole_period_asked(q, want):
    assert want in Q.exact(q, NOW, "HDFCBANK.NS")[0]


def test_figures_without_a_lookup_are_never_shown(ollama):
    lie = [*say("HDFC Bank closed at ₹1,542.00 today."), END]
    ollama["replies"] = [lie, [call("daily_record", symbol="INFY", date="2026-03-12"), END], [*say("It closed at ₹1,300."), END]]; assert "1,300" in ask("How is it doing?")
    assert "cannot be trusted" in ollama["seen"][1]["messages"][-1]["content"]
    ollama["replies"] = [lie, lie]
    with pytest.raises(Q.QwenError, match="without looking"): ask("How is it doing?")
    ollama["replies"] = [[*say("I am Qwen 3.5, and the app has 8 models. You said 12%."), END]]; assert "Qwen" in ask("What are you? 12%")


def test_todays_price_skips_the_model(monkeypatch):
    from core import live
    monkeypatch.setattr(live, "since_cutoff", lambda t: pd.Series([700., 705.], pd.to_datetime(["2026-12-22", "2026-12-23"])))
    for q in ("what is today's price of Infosys", "current price of infosys", "infosys price now"):
        a, t = Q.exact(q, NOW, None); assert "₹705.00" in a and "+0.71%" in a and t == "INFY.NS"
    assert Q.exact("91-Day Treasury Bill", NOW, "INFY.NS")[0].startswith("This app covers")
    monkeypatch.setattr(live, "since_cutoff", lambda t: pd.Series(dtype=float, index=pd.DatetimeIndex([])))
    assert "could not fetch today" in Q.exact("current price of infosys", NOW, None)[0]


def test_selected_stock_is_only_mentioned_when_none_is_named(ollama):
    hint = "\n(Stock selected in the app: HDFC Bank Limited, HDFCBANK.NS)"
    ollama["replies"] = [[*say("ok"), END], [*say("ok"), END]]; ask("What was ITC trading at last week?" + hint); ask("How is it doing?" + hint)
    a, b = [x["messages"][-1]["content"] for x in ollama["seen"]]; assert "HDFC" not in a and "HDFCBANK.NS" in b


@pytest.mark.parametrize("q", ["What might it be worth in 6 months?", "Give me a quick summary please", "How is it doing?", "Is it a good time?", "and which of them is riskier?"])
def test_everyday_words_are_not_companies(q):
    from core import assistant as A
    assert A._named(q, everyone=True) == []


def test_diary_questions_get_the_diary_and_not_the_backtest(ollama):
    ollama["replies"] = [[*say("Nothing is scored yet."), END]]
    Q.ask("qwen3.5:9b", [{"role": "user", "content": "How has the diary scored so far?"}], "2026-12-24", lambda n, a: None, lambda t: None)
    assert "The forecast diary, already looked up" in ollama["seen"][0]["messages"][-1]["content"]
