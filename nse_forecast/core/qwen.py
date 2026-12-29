"""Talks to a Qwen 3.5 model running on this computer through Ollama. It is given text and nothing else: no tools, and no access to the app's data. core/agent.py decides what text."""
from __future__ import annotations
import json, re, time, urllib.error, urllib.request

BASE = "http://127.0.0.1:11434"      # this computer only
THINK_LIMIT = 300
LIMIT = 150      # seconds for a whole answer, after which only the passages are shown
OPTIONS = {"num_ctx": 16384, "temperature": 0.2, "num_predict": 700, "presence_penalty": 0}      # the default penalty discourages repeating figures exactly


class QwenError(Exception):
    """Qwen could not answer; the message is fit to show to the user."""


def models() -> list[str]:
    """Qwen 3.5 versions installed in Ollama, or an empty list if Ollama is not running."""
    try:
        with urllib.request.urlopen(BASE + "/api/tags", timeout=1.5) as r:
            m = json.load(r).get("models", [])
    except (OSError, ValueError):
        return []
    size = {x["name"]: x.get("size", 0) for x in m if x.get("name", "").startswith("qwen3.5:") and "cloud" not in x["name"]}
    return sorted(size, key=size.get, reverse=True)


def options(think: bool = False) -> dict: return OPTIONS | ({"num_predict": 3000} if think else {})      # reasoning counts towards the length


def _chat(model: str, msgs: list, tools: list, on_text, until: float, think: bool = False) -> dict:
    body = {"model": model, "messages": msgs, "tools": tools, "stream": True, "think": think, "keep_alive": "15m", "options": options(think)}
    req = urllib.request.Request(BASE + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    text, thought, calls, done, counts = "", "", [], None, []
    try:
        with urllib.request.urlopen(req, timeout=max(5, until - time.monotonic())) as r:
            for line in r:
                if time.monotonic() > until:
                    raise QwenError("Qwen took too long")
                if not line.strip():
                    continue
                x = json.loads(line)
                if x.get("error"):
                    raise QwenError(f"Qwen stopped with an error ({str(x['error'])[:160]})")
                m = x.get("message", {}); calls += m.get("tool_calls") or []; thought += m.get("thinking") or ""
                if m.get("content"):
                    text += m["content"]
                    if "<" not in text[:12]: on_text(text)
                if x.get("done"):
                    done = x.get("done_reason") or "stop"; counts = _measured(x, done, thought)
    except urllib.error.HTTPError as e:
        raise QwenError(f"Ollama returned an error ({e.read()[:160].decode('utf-8', 'replace')})") from e
    except (OSError, ValueError) as e:
        raise QwenError("Qwen could not be reached or took too long") from e
    if done is None:
        raise QwenError("Qwen stopped before finishing its answer")
    return {"text": re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip(), "calls": calls, "done": done, "thought": thought, "counts": counts}


def _measured(x: dict, done: str, thought: str) -> list[tuple]:
    """Ollama's own counts and times for one reply, as (what, value, unit)."""
    s = lambda k: round(x[k] / 1e9, 3) if x.get(k) else None; n, sec = x.get("eval_count"), s("eval_duration")
    return [r for r in (("Tokens read", x.get("prompt_eval_count"), "tokens"), ("Tokens written", n, "tokens"), ("Time to load the model", s("load_duration"), "seconds"), ("Time to read the passages", s("prompt_eval_duration"), "seconds"), ("Time to write", sec, "seconds"),
                       ("Writing speed", round(n / sec, 1) if n and sec else None, "tokens a second"), ("Total time in Ollama", s("total_duration"), "seconds"), ("Why it stopped", {"stop": "It finished", "length": "It reached the length limit"}.get(done, done), ""), ("Its reasoning before the answer", thought, "")) if r[1]]


def _unfounded(answer: str, seen: str) -> list[str]:
    """Figures in the answer that are not in the passages, allowing for rounding."""
    have = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", seen) if x.strip(",")]; out = []
    have += [100 * float(x.replace(",", "")) for x in re.findall(r"(\d[\d,]*(?:\.\d+)?) billion", seen)]      # ₹1 billion is ₹100 crore, so that conversion is not an invented figure
    for x in re.findall(r"\d[\d,]*(?:\.\d+)?", re.sub(r"qwen ?3\.5|\bQ\d|\bFY ?\d+|\bCET-?1|\bAT-?1|\bTier 1", "", answer, flags=re.I)):
        x = x.rstrip(","); k = len(x.split(".")[1]) if "." in x else 0; v = float(x.replace(",", ""))
        if (v > 31 or k) and not any(abs(h - v) <= .5 * 10 ** -k + 1e-9 if v < 1e4 or k else abs(h - v) <= .5 + 1e-9 for h in have): out.append(x)
    return out


