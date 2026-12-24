"""Runs the Claude tool loop against a fake server: no key, no network, no cost."""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import anthropic
from core import assistant as A


def fake(replies, seen):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append(({k.lower(): v for k, v in self.headers.items()}, body))
            stop, content = replies[len(seen) - 1]
            out = json.dumps({"id": "msg_1", "type": "message", "role": "assistant", "model": A.MODEL, "content": content, "stop_reason": stop,
                              "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
            self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(out)))
            self.end_headers(); self.wfile.write(out)

        def log_message(self, *a): pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return anthropic.Anthropic(api_key="test", base_url=f"http://127.0.0.1:{srv.server_port}", max_retries=0)


def test_tool_loop():
    seen, steps = [], []
    c = fake([("tool_use", [{"type": "tool_use", "id": "t1", "name": "problem_history", "input": {"symbol": "YESBANK", "year": 2020}},
                            {"type": "tool_use", "id": "t2", "name": "event_drift", "input": {"symbol": "INFY", "event_type": "nonsense", "direction": "down"}}]),
              ("end_turn", [{"type": "text", "text": "It was placed under a moratorium."}])], seen)
    out = A.ask(c, [{"role": "user", "content": "Why did Yes Bank fall?"}], "2026-12-23", lambda n, a: steps.append(n))
    assert out == "It was placed under a moratorium." and steps == ["problem_history", "event_drift"]
    h, first = seen[0]
    assert first["model"] == A.MODEL and first["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in h["anthropic-beta"]
    assert "thread" not in first and len(first["tools"]) == 17
    res = json.dumps(seen[1][1]["messages"][-1]["content"])
    assert "moratorium" in res.lower() and "Choose from" in res


def test_refusal():
    assert "declined" in A.ask(fake([("refusal", [])], []), [{"role": "user", "content": "x"}], "2026-12-23")
