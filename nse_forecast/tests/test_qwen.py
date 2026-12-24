"""Talks to a fake Ollama server on this computer: nothing is installed or downloaded."""
import json, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import pandas as pd, pytest
from streamlit.testing.v1 import AppTest
from core import qwen as Q

NOW = pd.Timestamp("2026-12-23")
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


def test_only_qwen_versions_are_offered_largest_first(ollama):
    assert Q.models() == ["qwen3.5:9b", "qwen3.5:4b"]


def test_not_running(monkeypatch):
    monkeypatch.setattr(Q, "BASE", "http://127.0.0.1:9"); assert Q.models() == []
    with pytest.raises(Q.QwenError): Q._chat("qwen3.5:9b", [], [], lambda s: None, time.monotonic() + 5)


def test_period_lists_known_events():
    from core import record
    r = record.period("INFY.NS", "2019-10-01", "2019-10-31"); assert any("whistleblower" in e["title"].lower() for e in r["events"]) and r["biggest_fall"] < -15
    assert "whistleblower" in record.period_text(r, "Infosys").lower()


def test_tools_state_direction_and_volatility():
    from core import assistant as A
    assert A.daily_record("RELIANCE", "2026-03-04")["direction"] == "fell"
    m = A.find_stock("ITC")["matches"][0]; assert m["symbol"] == "ITC.NS" and 5 < m["yearly_volatility_pct"] < 60 and m["prices_since"].startswith("1996")


@pytest.mark.parametrize("q", ["What might it be worth in 6 months?", "Give me a quick summary please", "How is it doing?", "Is it a good time?", "and which of them is riskier?"])
def test_everyday_words_are_not_companies(q):
    from core import assistant as A
    assert A._named(q, everyone=True) == []


def test_billion_to_crore_is_not_an_invented_figure():
    assert not Q._unfounded("Net profit was ₹19,510 crore.", "Net profit ₹195.1 billion") and Q._unfounded("Net profit was ₹19,710 crore.", "Net profit ₹195.1 billion")
