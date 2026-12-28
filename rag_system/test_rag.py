"""Run with: python -m pytest test_rag.py. The embedding model, the language model and the web are replaced by stand-ins."""
import io, math, re, zipfile
import pytest
import rag


def fake(texts):
    out = []
    for t in texts:
        v = [0.0] * 256
        for w in re.findall(r"[a-z]{4,}", t.replace(rag.QUESTION_PREFIX, "").lower()): v[sum(ord(c) * 31 ** i for i, c in enumerate(w)) % 256] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1; out.append([x / n for x in v] if any(v) else [1.0] + v[1:])
    return out


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "DB_DIR", tmp_path / "db"); monkeypatch.setattr(rag, "embed", fake)


class Reply:
    def __init__(s, body=b"", kind="text/html; charset=utf-8", data=None, status=200): s.body, s.headers, s.data, s.status_code, s.ok, s.text, s.encoding = body, {"Content-Type": kind}, data, status, status < 400, str(data), "utf-8"
    def __enter__(s): return s
    def __exit__(s, *a): pass
    def raise_for_status(s):
        if not s.ok: raise rag.requests.HTTPError(f"{s.status_code}")
    def iter_content(s, n): yield s.body
    def json(s): return s.data


def docx(path, xml):
    with zipfile.ZipFile(path, "w") as z: z.writestr("word/document.xml", f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{xml}</w:body></w:document>')
    return path


P = lambda t, s="": f'<w:p>{f"<w:pPr><w:pStyle w:val={chr(34)}{s}{chr(34)}/></w:pPr>" if s else ""}<w:r><w:t>{t}</w:t></w:r></w:p>'
PAGE = """<html><head><title>Wind news</title><script>var secret=1</script></head><body><nav>Home About</nav><main><h1>Wind news</h1><p>Turbines were delivered in March<sup>[2]</sup>.</p>
<div class="sidebar">Buy shoes</div><div class="cookie-banner">Accept cookies</div><h2>Orders</h2><table><tr><th>Buyer</th><th>Size</th></tr><tr><td>Tata</td><td>400 MW</td></tr></table><ul><li>Delivery starts soon</li></ul>
<p>The adsorption plant in Loads City opened.</p><h2>References</h2><p>Smith 2020</p></main><footer>Copyright</footer></body></html>"""


def test_each_file_type_keeps_its_structure(tmp_path):
    (tmp_path / "a.md").write_text("# Intro\nHello there friend.\n```\n# not a heading\n```\n## Costs\nIt costs ₹50.", encoding="utf-8"); (tmp_path / "b.txt").write_text("First paragraph\nstill first.\n\nSecond paragraph.", encoding="utf-8")
    (tmp_path / "c.csv").write_text("Name;Price\nPump;500\n\nFan;20", encoding="utf-8")
    d = docx(tmp_path / "d.docx", P("Report", "Heading1") + P("Sales rose.") + "<w:tbl><w:tr><w:tc>" + P("Year") + "</w:tc><w:tc>" + P("2026") + "</w:tc></w:tr></w:tbl>")
    assert [h for h, _ in rag._markdown((tmp_path / "a.md").read_bytes())] == ["Intro", "Costs"]
    assert rag._plain((tmp_path / "b.txt").read_bytes()) == [("Paragraph 1", "First paragraph still first."), ("Paragraph 2", "Second paragraph.")]
    assert rag._csv((tmp_path / "c.csv").read_bytes()) == [("Row 1", "Name: Pump; Price: 500"), ("Row 2", "Name: Fan; Price: 20")]
    assert rag._docx(d.read_bytes()) == [("Report", "Report\nSales rose.\nYear | 2026")]


def test_a_web_page_loses_its_boilerplate_only():
    parts = dict(rag._html(PAGE.encode())); text = "\n".join(parts.values())
    assert set(parts) == {"Wind news", "Orders"} and "Tata | 400 MW" in parts["Orders"] and "Delivery starts soon" in text and "Loads City" in text and "in March." in text
    assert not re.search("secret|Home About|Buy shoes|cookies|Copyright|Smith", text)


def test_chunks_are_whole_sentences_with_overlap():
    S = [f"Sentence number {i} says something about item {i} in some detail." for i in range(200)]; C = rag.chunk([(f"Page {i // 40 + 1}", " ".join(S[i:i + 40])) for i in range(0, 200, 40)])
    assert len(C) > 3 and C[0]["page_or_section"].startswith("Page"); seen = []
    for a, b in zip(C, C[1:]):
        x, y = a["text"].split("\n"), b["text"].split("\n"); n = next(i for i in range(len(x), 0, -1) if x[-i:] == y[:i]); assert 0 < rag.count_tokens("\n".join(x[-n:])) <= rag.OVERLAP_TOKENS
    for c in C: assert rag.count_tokens(c["text"]) <= rag.CHUNK_TOKENS and all(s in S for s in c["text"].split("\n")); seen += c["text"].split("\n")
    assert set(seen) == set(S)


def test_awkward_text_still_fits():
    assert rag._sentences("Dr. Rao paid Rs. 500 to Acme Ltd. Then she left. It rained.") == ["Dr. Rao paid Rs. 500 to Acme Ltd. Then she left.", "It rained."]
    for s in ("word " * 3000, "x" * 20000, "9" * 5000): C = rag.chunk([("Page 1", s)]); assert C and all(rag.count_tokens(c["text"]) <= rag.CHUNK_TOKENS for c in C) and sum(len(c["text"].replace(" ", "").replace("\n", "")) for c in C) >= len(s.replace(" ", ""))
    assert rag.chunk([]) == [] and rag._where(["Page 4", "Page 5"]) == "Pages 4-5" and rag._where(["A", "B", "C", "D"]) == "A; B; C and 1 more"


def test_storing_replacing_and_removing(tmp_path):
    f = tmp_path / "n.txt"; f.write_text("The warehouse in Pune holds spare turbines."); one = lambda: rag.ingest_files([f])[0]["status"]
    assert one() == "added" and one() == "already stored"; f.write_text("The warehouse in Surat holds spare turbines."); assert one() == "replaced"
    r = rag.retrieve_context("spare turbines warehouse"); assert len(r) == 1 and "Surat" in r[0]["text"] and 0 < r[0]["similarity"] <= 1 and {"source_name", "source_type", "page_or_section", "chunk_id"} <= set(r[0]) and r[0]["source_type"] == "file"
    assert rag.remove_source("n.txt") == 1 and rag.list_sources() == [] and f.exists()


def test_one_bad_source_does_not_stop_the_others(tmp_path, monkeypatch):
    (tmp_path / "ok.txt").write_text("A perfectly readable sentence is here."); (tmp_path / "bad.docx").write_bytes(b"nope"); (tmp_path / "x.exe").write_bytes(b"1"); (tmp_path / "e.txt").write_text("")
    assert [r["status"] for r in rag.ingest_files([tmp_path / n for n in ("bad.docx", "x.exe", "e.txt", "gone.txt", "ok.txt")])] == ["failed"] * 4 + ["added"]
    monkeypatch.setattr(rag.requests, "get", lambda u, **k: Reply(status=404) if "gone" in u else Reply(b"\x89PNG", "image/png") if "png" in u else Reply(PAGE.encode()))
    assert [r["status"] for r in rag.ingest_web(["https://a.b/gone", "https://a.b/png", "ftp://a.b/c", "https://a.b/ok"])] == ["failed"] * 3 + ["added"]
    assert rag.retrieve_context("turbines orders", source_type="web")[0]["source_name"] == "https://a.b/ok" and all(c["source_type"] == "file" for c in rag.retrieve_context("turbines", source_type="file"))


def test_the_prompt_is_the_agreed_one():
    c = [{"source_name": "r.pdf", "page_or_section": "Page 4", "similarity": .8123, "text": "Braces {user_query} stay."}]; p = rag.build_prompt("What {now}?", c)
    assert "[Source: r.pdf | Location: Page 4 | Similarity: 0.81]\nBraces {user_query} stay." in p and "USER QUESTION:\nWhat {now}?\n\nANSWER:" in p
    assert p.startswith("SYSTEM ROLE:\nYou are a precise") and 'explicitly state: "The provided files and web sources do not contain enough information to answer this," and summarize' in p


def test_answers_carry_checked_citations(tmp_path, monkeypatch):
    assert rag.NOT_ENOUGH in rag.generate_answer("anything")["answer"]
    (tmp_path / "n.txt").write_text("The warehouse in Pune holds spare turbines."); rag.ingest_files([tmp_path / "n.txt"]); sent = []
    monkeypatch.setattr(rag.requests, "post", lambda u, json, timeout: sent.append(json) or Reply(data={"message": {"content": "Pune [Source: N.txt, Paragraph 1]. Also [Source: made-up.pdf, Page 2]."}, "done_reason": "stop"}))
    r = rag.generate_answer("where is the warehouse"); assert r["sources"][0]["cited"] and r["unmatched_citations"] == ["made-up.pdf, Page 2"] and "Pune holds" in sent[0]["messages"][0]["content"]


def test_pdf_tables_keep_labels_beside_figures(monkeypatch):
    text = "Annual results were weak this year for the whole group and its many customers.\n\nRevenue Loss Tax\n\n500 20 3\f"; table = "Annual results were weak\n  Revenue      500     400\n  Loss       (20.5)   10\n  Tax     3     2\f"; calls = []
    def run(cmd, **k):
        calls.append(cmd[1]); return type("R", (), {"returncode": int(cmd[1] == "-table" and poppler), "stdout": (table if cmd[1] in ("-table", "-layout") else text).encode()})
    monkeypatch.setattr(rag.shutil, "which", lambda n: "pdftotext"); monkeypatch.setattr(rag.subprocess, "run", run)
    for poppler in (False, True): (where, t), = rag._pdf(b"%PDF"); assert where == "Page 1" and "Loss | (20.5) | 10" in t and "weak this year" in t
    assert "-layout" in calls      # the other version of the program has no -table


def test_metadata_holds_the_chunk_itself(tmp_path):
    f = tmp_path / "n.txt"; f.write_text("\n\n".join(f"Turbine number {i} was delivered to the warehouse in Pune on time." for i in range(120))); n = rag.ingest_files([f])[0]["chunks"]
    g = rag.collection().get(include=["metadatas", "documents"]); assert n > 1 and sorted(m["chunk_number"] for m in g["metadatas"]) == list(range(1, n + 1))
    for m, d in zip(g["metadatas"], g["documents"]): assert m["chunk_text"] == d and m["total_chunks"] == n and m["char_count"] == len(d) and m["token_count"] == rag.count_tokens(d)
    assert rag.retrieve_context("turbine")[0]["chunk_text"]
