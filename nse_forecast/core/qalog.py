"""The question log: every question to the assistant, its answer and everything known about how it was made, in one CSV file on this computer.

The file has one detail per row, so one question fills a few hundred rows. Every row repeats the question's id, time, stock and text, so the file can be filtered in a spreadsheet.
It holds the user's questions and text from their files, so it is kept in data/log, outside git, and is never sent anywhere."""
from __future__ import annotations
import csv, io, re, threading, uuid
from collections import Counter
import pandas as pd
from core import agent, assistant as A, data, files, machine, qwen, vectors

DIR = data.DATA / "log"
COLUMNS = ["answer_id", "asked_at", "stock", "company", "question", "section", "number", "item", "value", "unit"]
LONGEST = 32000      # Excel cuts a cell at 32,767 characters
_lock = threading.Lock()


def _file(): return DIR / "assistant_log.csv"
def _waiting(): return DIR / "waiting.csv"


def _text(v) -> str:
    if v is None: return ""
    if isinstance(v, bool): return "Yes" if v else "No"
    if isinstance(v, (list, tuple, set)): return ", ".join(map(str, v))
    return str(v).replace("\0", "")


def _safe(s: str) -> str:
    """A spreadsheet would run a cell that starts like a formula. Text from files and the web must not be able to do that."""
    return "'" + s if s[:1] in "=+-@\t\r" and s and not re.fullmatch(r"[-+]?[\d,]*\.?\d+", s) else s


def rag(got: dict | None, T, calls: list = ()) -> tuple[str, str]:
    """Was the answer made by the RAG pipeline (passages found in files or on the web, then given to a language model)? Returns the answer and the reason."""
    if got is None:
        if any(n in ("search_companies", "company_files") for n, _ in calls): return "Yes", "Claude was given passages found by searching the stored company data."
        return "No", "Claude used the app's own tools." if calls else "No passages were found and given to a language model."
    found = [s for s in got["sources"] if s["type"] != "app page"]; asked = any(s["step"].startswith("Qwen wrote") for s in T.steps)
    if found and asked: return "Yes", f"{len(found)} passages were found in your files or on the web and given to Qwen, which was asked to answer only from what it was given." + (f" It was also given {n} calculated by the app's own pages." if (n := len(got["sources"]) - len(found)) else "")
    if found: return "Search only", "Passages were found, but no language model wrote an answer from them."
    if got["sources"]: return "No", "The answer comes from figures that the app's own pages calculated, not from passages found in files or on the web."
    return "No", "No passage was found, or the question was not about NSE stocks."


def rows(question: str, answer: str, asked, T, W, *, engine: str, got: dict | None = None, model: str | None = None, think: bool = False, steps: list = (), calls: list = (), stock: str | None = None, selected: str | None = None, before: list = (), start: str = "") -> list[dict]:
    """Everything known about one answer, one detail per row."""
    out = []; d = got["details"] if got else {}; S = got["sources"] if got else []; name = data.companies().Name
    about = [c["symbol"] for c in d["companies"]] if got else [stock[:-3]] if stock else []; used, why = rag(got, T, calls)
    base = {"answer_id": f"{asked:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}", "asked_at": f"{asked:%Y-%m-%d %H:%M:%S}", "stock": ", ".join(about), "company": ", ".join(name.get(x + ".NS", x) for x in about), "question": question}

    def add(section, item, value, unit="", number=""):
        s = _text(value)
        if s == "": return
        parts = [s[i:i + LONGEST] for i in range(0, len(s), LONGEST)]
        out.extend(base | {"section": section, "number": str(number), "item": item + (f" (part {n} of {len(parts)})" if len(parts) > 1 else ""), "value": p, "unit": unit} for n, p in enumerate(parts, 1))
    mode = {"Stock agent": "Stock agent (Qwen on this computer)", "Claude": "Claude (Anthropic's API)"}.get(engine, "App data (rules, no AI model)")
    writer = d.get("written_by") if got else model; cited = [s for s in S if s["used_in_answer"]]

    add("Summary", "Question", question); add("Summary", "Answer", answer); add("Summary", "Time taken", round(T.seconds, 2), "seconds"); add("Summary", "RAG pipeline used", used); add("Summary", "Why", why)
    add("Summary", "Answered by", mode); add("Summary", "Written by the model", writer or "No model. The app wrote this text itself."); add("Summary", "Result", d.get("status") or "answered")
    if got: add("Summary", "Passages read", len(S)); add("Summary", "Passages cited in the answer", len(cited))
    add("Summary", "Sources cited", "; ".join(dict.fromkeys(f"{s['title']}" + (f", page {s['page']}" if s["page"] else "") for s in cited)))

    add("Question", "Asked at", f"{asked:%d %B %Y, %H:%M:%S}"); add("Question", "Time zone", asked.strftime("%Z")); add("Question", "Characters", len(question)); add("Question", "Words", len(question.split()))
    add("Question", "Stock open in the app", selected and selected[:-3]); add("Question", "Forecasts start from", start); add("Question", "It was allowed to read", d.get("allowed_data")); add("Question", "Think longer", think if got else None)
    add("Question", "Nothing used after", d.get("nothing_after")); add("Conversation memory", "Earlier questions given with this one", len(before))
    for i, x in enumerate(before, 1): add("Conversation memory", "Earlier question", x, number=i)

    for i, x in enumerate(about, 1):
        if x + ".NS" not in name.index: continue
        r = data.companies().loc[x + ".NS"]
        for item, v, u in (("Symbol", x, ""), ("Name", r.Name, ""), ("Industry", r.Industry, ""), ("Listed on", r.Listed, ""), ("Close on 30 October 2026", r.Close, "₹"), ("Average daily trade", round(r.Turnover_cr, 2), "₹ crore"), ("Days of prices stored", r.Days, ""), ("First stored price", f"{r.First:%Y-%m-%d}", ""), ("Last stored price", f"{r.Last:%Y-%m-%d}", "")):
            if not pd.isna(v): add("Stock", item, v, u, i)

    add("Answer", "Characters", len(answer)); add("Answer", "Words", len(answer.split())); add("Answer", "Figures in it", len(re.findall(r"\d[\d,]*(?:\.\d+)?", agent.CITE.sub("", answer))))
    if got: add("Answer", "Source numbers cited", sorted({s["number"] for s in cited}))

    for i, s in enumerate(steps, 1): add("Work done, as shown on the page", "Step", s, number=i)
    for i, (n, a) in enumerate(calls, 1): add("Work done, as shown on the page", f"Tool {n}", a, number=i)
    for i, s in enumerate(T.steps, 1):
        add("Execution time", s["step"], f"{s['seconds']:.3f}", "seconds", i); add("Work done", s["step"], s["note"] or "Done", number=i); add("Work done", s["step"] + ": started after", f"{s['start']:.3f}", "seconds", i); add("Work done", s["step"] + ": part of", s["within"], number=i)
    top = sum(s["seconds"] for s in T.steps if not s["within"]); add("Execution time", "Everything else", f"{max(0, T.seconds - top):.3f}", "seconds"); add("Execution time", "Whole answer", f"{T.seconds:.3f}", "seconds")

    add("RAG pipeline", "Used", used); add("RAG pipeline", "Why", why)
    if got:
        ran = {s["step"] for s in T.steps}; meaning, words = "Searched your files by meaning" in ran, "Searched your files by keyword" in ran
        add("RAG pipeline", "Files searched", d["files_searched"]); add("RAG pipeline", "Web items read", d["web_items_read"]); add("RAG pipeline", "Sources that could not be read", d["sources_unavailable"]); add("RAG pipeline", "App pages used", d["app_pages_used"])
        add("RAG pipeline", "Search by meaning ran", meaning); add("RAG pipeline", "Search by keyword ran", words)
        for k, v in Counter(s["found_by"] for s in S).items(): add("RAG pipeline", f"Passages found by: {k}", v)
        for k, v in Counter(s["type"] for s in S).items(): add("RAG pipeline", f"Passages from: {k}", v)
        if meaning or words:
            for item, v in (("Embedding model", vectors.MODEL), ("Vector database", "ChromaDB, on this computer"), ("Likeness measure", "Cosine"), ("Lowest likeness accepted", agent.NEAR), ("Keyword method", "BM25 with finance synonyms"), ("How the two lists are joined", "Reciprocal rank fusion")): add("RAG pipeline", item, v)
            if n := vectors.counts(): add("RAG pipeline", "File passages in the vector database", n[0]); add("RAG pipeline", "Web items in the vector database", n[1])
        n = 0
        for t in (x + ".NS" for x in about):
            if not d["files_searched"]: break
            for f in files.documents(t):
                n += 1; mine = [s for s in S if s["type"] == "your file" and s["title"] == f["title"]]
                for item, v in (("Title", f["title"]), ("Filed under", t[:-3]), ("About another company", f.get("about")), ("Report date", f.get("date")), ("Pages", f.get("pages")), ("Passages stored", f.get("passages")), ("File id", f.get("id")), ("Written by", files.author(t, f["id"])), ("Passages given to the assistant", len(mine)), ("Passages cited", sum(s["used_in_answer"] for s in mine))): add("Files searched", item, v, number=n)

    LABEL = {"used_in_answer": "Cited in the answer", "type": "Kind", "title": "Title", "publisher": "Publisher", "url": "Link", "page": "Page", "published": "Published", "read_at": "Read at", "symbol": "Stock", "found_by": "Found by", "relevance": "Relevance (0 to 1)"}
    for s in S:
        for k, label in LABEL.items(): add("Source", label, s[k], number=s["number"])
        c = s["chunk"]; add("Source", "Chunk id", c["id"], number=s["number"]); add("Source", "Chunk length", c["characters"], "characters", s["number"]); add("Source", "Chunk text", c["text"], number=s["number"])

    if writer or any(f[0] == "Language model" for f in T.facts):
        add("Language model", "Model", model)
        if engine == "Stock agent":
            o = qwen.options(think)
            for item, v, u in (("Longest text it can hold here", o["num_ctx"], "tokens"), ("Longest answer allowed", o["num_predict"], "tokens"), ("Temperature", o["temperature"], ""), ("Time limit", qwen.THINK_LIMIT if think else qwen.LIMIT, "seconds"), ("Tools it could use", "None", "")): add("Language model", item, v, u)
    many, seen = Counter((s, i) for s, i, _, _ in T.facts), Counter()      # a model that replies more than once has each reply's counts numbered
    for s, i, v, u in T.facts: seen[s, i] += 1; add(s, i, v, u, seen[s, i] if many[s, i] > 1 else "")
    add("Language model", "Tokens written in all replies", sum(v for _, i, v, _ in T.facts if i == "Tokens written") or None, "tokens")

    for item, v, u in W.rows(): add("Memory", item, v, u)
    for item, v, u in machine.hardware(): add("Hardware", item, v, u)
    for item, v, u in machine.software() + (machine.models([x for x in (model, vectors.MODEL) if x]) if engine == "Stock agent" else []): add("Software", item, v, u)
    add("Record", "Rows for this question", len(out) + 1)
    return out


def to_csv(R: list[dict], header: bool = True) -> bytes:
    f = io.StringIO(); w = csv.DictWriter(f, COLUMNS)
    if header: w.writeheader()
    w.writerows({k: _safe(_text(r[k])) for k in COLUMNS} for r in R); return (b"\xef\xbb\xbf" if header else b"") + f.getvalue().encode("utf-8")      # the mark at the start lets Excel show ₹ correctly


def save(R: list[dict]) -> bool:
    """Adds an answer to the log. Excel locks a file it has open; then the rows wait in a second file, go in with a later answer, and False is returned."""
    with _lock:
        DIR.mkdir(parents=True, exist_ok=True); late = _waiting().read_bytes() if _waiting().exists() else b""; new = to_csv(R, False)
        try:
            with open(_file(), "ab") as f: f.write((to_csv([]) if f.tell() == 0 else b"") + late + new)
        except PermissionError:
            with open(_waiting(), "ab") as f: f.write(new)
            return False
        _waiting().unlink(missing_ok=True); return True


def size() -> int: return sum(p.stat().st_size for p in (_file(), _waiting()) if p.exists())


def download(symbol: str | None = None) -> bytes:
    """The whole log, or only the answers about one stock."""
    with _lock: raw = b"".join(p.read_bytes() for p in (_file(), _waiting()) if p.exists())
    if symbol is None: return raw if raw.startswith(b"\xef\xbb\xbf") else to_csv([]) + raw
    f = io.StringIO(); w = csv.writer(f); w.writerow(COLUMNS); i = COLUMNS.index("stock")
    w.writerows(r for r in csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline="")) if len(r) > i and symbol in r[i].split(", ")); return b"\xef\xbb\xbf" + f.getvalue().encode("utf-8")
