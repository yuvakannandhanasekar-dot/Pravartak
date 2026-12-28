"""A complete Retrieval-Augmented Generation (RAG) system that runs on this computer.

Stage 1  ingest_files(), ingest_web()   parse -> chunk -> embed -> store in ChromaDB
Stage 2  retrieve_context()             embed the question -> cosine similarity -> top K chunks
         generate_answer()              fill the prompt template -> LLM -> grounded answer with citations

Setup:   pip install chromadb requests beautifulsoup4 lxml
         ollama pull qwen3-embedding:0.6b
         ollama pull qwen3.5:9b
         PDFs also need the free program pdftotext, which comes with Git for Windows (or poppler-utils on Linux and macOS).

Use:     python rag.py add report.pdf notes.docx https://example.com/article
         python rag.py ask "What does the report say about revenue?"
         python rag.py ask "..." --json      the answer with all metadata, including each chunk's text
         python rag.py list
         python rag.py remove report.pdf
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------- settings
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = "qwen3-embedding:0.6b"                       # used for both chunks and questions; changing it starts a new collection
LLM_MODEL = os.environ.get("RAG_LLM", "qwen3.5:9b")        # any chat model in Ollama, for example a Llama
DB_DIR = Path(os.environ.get("RAG_DB", Path(__file__).with_name("rag_db")))
CHUNK_TOKENS, OVERLAP_TOKENS, TOP_K = 500, 75, 5
MAX_DOWNLOAD = 20_000_000                                  # bytes read from one web page
QUESTION_PREFIX = "Instruct: Given a question, retrieve passages that answer it\nQuery: "      # this embedding model expects it on questions only

NOT_ENOUGH = "The provided files and web sources do not contain enough information to answer this"
PROMPT = f"""SYSTEM ROLE:
You are a precise, analytical AI assistant. Answer the user's question accurately by synthesizing information strictly from the retrieved context passages below (sourced from uploaded files and ingested web pages).

GROUNDING & FORMATTING RULES:
1. Rely ONLY on the provided context. Do not use outside assumptions or unverified facts.
2. If the context lacks enough information to answer the question, explicitly state: "{NOT_ENOUGH}," and summarize what related details ARE available.
3. Cite your sources inline after key claims using the exact source label provided (e.g., [Source: report.pdf, Page 4] or [Source: https://example.com]).
4. If sources contain conflicting details, present both viewpoints clearly rather than guessing.
5. Adapt your response format to fit the question type (concise bullets for lists, tables for comparisons, step-by-step explanations for workflows, or clear paragraphs for summaries).

RETRIEVED CONTEXT:
{{retrieved_chunks}}

USER QUESTION:
{{user_query}}

ANSWER:
"""


class RagError(Exception):
    """Something went wrong that the user can act on; the message says what."""


# A parsed document is a list of (location, text) pairs. Location is "Page 4", a heading, or "Rows 1-20".
# Each line of the text is a paragraph, a list item or a table row.
Parts = list[tuple[str, str]]


# ================================================================ STAGE 1: INGESTION
# ---------------------------------------------------------------- file parsers
def _tidy(s: str) -> str:
    return re.sub(r"[^\S\n]+", " ", s).strip()


def _pdf(raw: bytes) -> Parts:
    """Text by page. Table rows are read in a second pass that keeps each label beside its figures."""
    exe = shutil.which("pdftotext") or next((str(p) for root in (r"C:\Program Files\Git", r"C:\Program Files (x86)\Git") for p in Path(root).glob("*/bin/pdftotext.exe")), None)
    if not exe:
        raise RagError("Reading PDFs needs pdftotext. It comes with Git for Windows, or with poppler-utils.")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d, "in.pdf")
        f.write_bytes(raw)

        def read(*mode):
            r = subprocess.run([exe, *mode, "-enc", "UTF-8", str(f), "-"], capture_output=True, timeout=600)
            if r.returncode:
                if mode == ("-table",):
                    return read("-layout")                                           # the poppler version of pdftotext has no -table
                raise RagError("That PDF could not be read. It may be damaged or protected by a password.")
            return r.stdout.decode("utf-8", "replace").split("\f")
        prose, tables = read(), read("-table")
    # a line at the top or bottom of most pages is a running header or footer
    edges = {}
    for page in prose:
        lines = [_tidy(x) for x in page.splitlines() if x.strip()]
        for x in set(lines[:2] + lines[-2:]):
            edges[x] = edges.get(x, 0) + 1
    running = {x for x, n in edges.items() if len(prose) >= 4 and n > len(prose) / 2}
    out = []
    for n, page in enumerate(prose, 1):
        rows = [re.sub(r"\s{2,}", " | ", x.strip()) for x in (tables[n - 1] if n <= len(tables) else "").splitlines() if x.strip() and _tidy(x) not in running]
        figures = len(re.findall(r"\d", page)) / max(1, len(re.sub(r"\s", "", page)))
        if figures > .15 and rows:                                                   # a page of tables: rows only
            text = "\n".join(rows)
        else:
            page = "\n".join(x for x in page.splitlines() if _tidy(x) not in running)
            page = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", page)                       # a word split at the end of a line
            text = "\n".join(_tidy(x.replace("\n", " ")) for x in re.split(r"\n\s*\n", page) if x.strip())
            rows = [x for x in rows if re.match(r"\W*[A-Za-z]", x) and len(re.findall(r"\| *[(₹$`-]*\d[\d,.]*[)%]?(?= *(?:\||$))", x)) >= 2]
            text += "\n" + "\n".join(rows) if len(rows) >= 3 else ""                 # a page of text with a table in it: both
        if text:
            out.append((f"Page {n}", text))
    return out


def _docx(raw: bytes) -> Parts:
    """Paragraphs and tables under their headings. A .docx file is a zip file with XML inside."""
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
        if z.getinfo("word/document.xml").file_size > 200_000_000:
            raise RagError("That Word file is too large.")
        xml = z.read("word/document.xml")
        if b"<!DOCTYPE" in xml[:2000]:                                               # Word never writes one, and it can be used to exhaust memory
            raise RagError("That Word file is not valid.")
        body = ElementTree.fromstring(xml).find(w + "body")
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as e:
        raise RagError("That is not a readable .docx file.") from e
    say = lambda el: "".join(x.text or "" if x.tag == w + "t" else " " for x in el.iter() if x.tag in (w + "t", w + "tab", w + "br")).strip()
    parts, head, lines = [], "Beginning", []
    for el in body if body is not None else []:
        if el.tag == w + "p" and (text := say(el)):
            style = el.find(f"{w}pPr/{w}pStyle")
            if style is not None and re.match(r"(?i)heading|title", style.get(w + "val", "")):
                parts.append((head, "\n".join(lines)))
                head, lines = text[:100], []
            lines.append(text)
        elif el.tag == w + "tbl":
            lines += [" | ".join(" ".join(filter(None, map(say, c.iter(w + "p")))) for c in row.findall(w + "tc")) for row in el.iter(w + "tr")]
    return [(h, t) for h, t in parts + [(head, "\n".join(lines))] if t.strip()]


def _markdown(raw: bytes) -> Parts:
    parts, head, lines, code = [], "Beginning", [], False
    for x in _decode(raw).splitlines():
        code ^= x.lstrip().startswith("```")                                         # a # inside a code block is not a heading
        if not code and (m := re.match(r"#{1,6}\s+(.+?)\s*#*$", x)):
            parts.append((head, "\n".join(lines)))
            head, lines = m[1][:100], [m[1]]
        elif x.strip():
            lines.append(_tidy(x))
    return [(h, t) for h, t in parts + [(head, "\n".join(lines))] if t.strip()]


def _plain(raw: bytes) -> Parts:
    """Plain text has no pages or headings, so its paragraphs are counted."""
    P = [_tidy(p.replace("\n", " ")) for p in re.split(r"\n\s*\n", _decode(raw).replace("\r\n", "\n")) if p.strip()]
    return [(f"Paragraph {i}", p) for i, p in enumerate(P, 1)]


def _csv(raw: bytes) -> Parts:
    """Each row becomes "column: value" pairs, so that a chunk makes sense without the header row."""
    text = _decode(raw)
    first = next((x for x in text.splitlines() if x.strip()), "")
    rows = [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=max(",;\t|", key=first.count)) if any(c.strip() for c in r)]
    if len(rows) < 2:
        return [("Row 1", " | ".join(rows[0]))] if rows else []
    head = rows[0]
    return [(f"Row {n}", "; ".join(f"{head[i].strip() if i < len(head) else 'column ' + str(i + 1)}: {c.strip()}" for i, c in enumerate(r) if c.strip())) for n, r in enumerate(rows[1:], 1)]


def _decode(raw: bytes) -> str:
    for enc in ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", "replace")


PARSERS = {".pdf": _pdf, ".docx": _docx, ".md": _markdown, ".markdown": _markdown, ".txt": _plain, ".csv": _csv}

# ---------------------------------------------------------------- web parser
JUNK_TAGS = ["script", "style", "noscript", "template", "nav", "header", "footer", "aside", "form", "button", "iframe", "svg", "dialog"]
JUNK_NAMES = re.compile(r"(?:^|[-_\s])(?:ads?|advert\w*|banner|cookie\w*|consent|sidebar|menu|navbar|nav|breadcrumbs?|footer|share|social|related|newsletter|subscribe|popup|modal|comments?|promo\w*|navbox|reflist|editsection|toc)(?:$|[-_\s])", re.I)

LINK_LISTS = re.compile(r"(?:references|external links|further reading|see also|bibliography|citations)", re.I)


def _html(raw: bytes, charset: str | None = None) -> Parts:
    """The main text of a page under its headings, without menus, adverts, scripts and footers."""
    soup = BeautifulSoup(raw, "lxml", from_encoding=charset)
    title = _tidy(soup.title.get_text(" ")) if soup.title else ""
    root = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.find("article") or soup.body or soup
    for el in root.find_all(JUNK_TAGS):
        el.decompose()
    whole = len(root.get_text())
    for el in root.find_all(True):
        if el.decomposed or el.name in ("html", "body", "main", "article"):
            continue
        name = " ".join([*(el.get("class") or []), el.get("id") or "", el.get("role") or ""])
        if (JUNK_NAMES.search(name) or el.get("aria-hidden") == "true") and len(el.get_text()) < .5 * whole:      # never the bulk of the page
            el.decompose()
    parts, head, lines = [], title[:100] or "Beginning", [title] if title else []
    blocks = ["h1", "h2", "h3", "h4", "p", "li", "tr", "pre", "blockquote", "dt", "dd"]
    for el in root.find_all(blocks):
        if el.name not in ("h1", "h2", "h3", "h4") and el.find_parent(["tr", "li", "p", "pre", "blockquote", "dd"]):
            continue                                                                 # already read as part of the element around it
        text = " | ".join(filter(None, (_tidy(c.get_text(" ").replace("\n", " ")) for c in el.find_all(["td", "th"])))) if el.name == "tr" else _tidy(el.get_text(" ").replace("\n", " "))
        text = re.sub(r"\s*\[\s*(?:\d+|edit)\s*\]", "", re.sub(r"\s+([,.;:!?)])", r"\1", text))
        if not text:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            parts.append((head, "\n".join(lines)))
            head, lines = text[:100], [text]
        else:
            lines.append(text)
    parts = [(h, t) for h, t in parts + [(head, "\n".join(lines))] if t.strip() and t != h]          # a heading with nothing under it says nothing
    whole = sum(len(t) for _, t in parts)
    parts = [(h, t) for h, t in parts if not LINK_LISTS.fullmatch(h)]
    if whole < .4 * len(_tidy(re.sub(r"\s+", " ", root.get_text(" ")))):                                          # a page built without paragraphs
        parts = [(title or "Page text", "\n".join(filter(None, map(_tidy, root.get_text("\n").splitlines()))))]
    return [(h, t) for h, t in parts if t.strip()]


# ---------------------------------------------------------------- chunking
SENTENCE = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bMrs)(?<!\bRs)(?<!\bNo)(?<!\bvs)(?<!\bSt)(?<!\bLtd)(?<!\bInc)(?<!\bFig)(?<!e\.g)(?<!i\.e)(?<!\b[A-Z])[.!?][\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9₹$])")


def count_tokens(s: str) -> int:
    """About how many tokens a text has: one for each short word or sign, more for long words and numbers."""
    return sum(1 + (len(x) - 1) // (2 if x[0].isdigit() else 7) for x in re.findall(r"\d+|[^\W\d_]+|[^\w\s]", s))


def _sentences(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        start = 0
        for m in SENTENCE.finditer(line):
            out.append(line[start:m.end()].strip())
            start = m.end()
        out.append(line[start:].strip())
    whole = []
    for s in filter(None, out):                                                      # a sentence longer than a chunk has to be cut between words
        while count_tokens(s) > CHUNK_TOKENS:
            w = s.split(" ")
            n = len(w)
            while n > 1 and count_tokens(" ".join(w[:n])) > CHUNK_TOKENS:
                n = max(1, int(n * .8))
            if n == 1 and count_tokens(w[0]) > CHUNK_TOKENS:                         # one endless "word", such as encoded data
                w = [w[0][:CHUNK_TOKENS], w[0][CHUNK_TOKENS:], *w[1:]]
            whole.append(" ".join(w[:n]))
            s = " ".join(w[n:])
        if s:
            whole.append(s)
    return whole


def _where(places: list[str]) -> str:
    """One label for the places a chunk covers: "Pages 4-5", "Rows 1-20", or up to three headings."""
    p = list(dict.fromkeys(places))
    m = [re.fullmatch(r"(Page|Row|Paragraph) (\d+)", x) for x in p]
    if len(p) > 1 and all(m):
        return f"{m[0][1]}s {m[0][2]}-{m[-1][2]}"
    return "; ".join(p[:3]) + (f" and {len(p) - 3} more" if len(p) > 3 else "")


def chunk(parts: Parts) -> list[dict]:
    """Overlapping chunks of whole sentences: up to CHUNK_TOKENS each, starting with the last OVERLAP_TOKENS or so of the one before."""
    S = [(where, s, count_tokens(s)) for where, text in parts for s in _sentences(text)]
    out, now, size, fresh = [], [], 0, 0

    def close():
        out.append({"text": "\n".join(s for _, s, _ in now), "page_or_section": _where([w for w, _, _ in now])})
    for item in S:
        if now and size + item[2] > CHUNK_TOKENS:
            close()
            keep, n = [], 0
            for x in reversed(now):
                if n + x[2] > OVERLAP_TOKENS or n + x[2] + item[2] > CHUNK_TOKENS:
                    break
                keep.insert(0, x)
                n += x[2]
            now, size, fresh = keep, n, 0
        now.append(item)
        size += item[2]
        fresh += 1
    if fresh:
        close()
    return out


# ---------------------------------------------------------------- embedding and storage
def embed(texts: list[str]) -> list[list[float]]:
    """The only place where text becomes vectors, so chunks and questions always use the same model."""
    out = []
    for i in range(0, len(texts), 32):
        try:
            r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts[i:i + 32], "keep_alive": "15m"}, timeout=180)
        except requests.RequestException as e:
            raise RagError(f"Ollama could not be reached at {OLLAMA}. Is it running?") from e
        if r.status_code == 404:
            raise RagError(f"The embedding model is missing. Run: ollama pull {EMBED_MODEL}")
        if not r.ok:
            raise RagError(f"The embedding model failed: {r.text[:200]}")
        out += r.json()["embeddings"]
    return out


@lru_cache(4)
def _open(path: str):
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def collection():
    """The persistent vector database, set to cosine similarity."""
    return _open(str(DB_DIR)).get_or_create_collection("chunks-" + re.sub(r"\W+", "-", EMBED_MODEL), embedding_function=None, configuration={"hnsw": {"space": "cosine"}})


def _store(parts: Parts, name: str, kind: str, address: str) -> dict:
    """Chunks, embeds and saves one document. An earlier copy of the same document is replaced once the new one is safely stored."""
    chunks = chunk(parts)
    if sum(len(c["text"]) for c in chunks) < 20:
        raise RagError("No readable text was found. A PDF may be a scan, and a web page may need a browser to show its text.")
    col = collection()
    key = hashlib.sha256(address.encode()).hexdigest()[:12]
    version = hashlib.sha256(repr((parts, CHUNK_TOKENS, OVERLAP_TOKENS, EMBED_MODEL, "title, chunk data")).encode()).hexdigest()[:8]
    ids = [f"{key}-{version}-{i:05d}" for i in range(len(chunks))]
    old = set(col.get(where={"address": address}, include=[])["ids"])
    if old == set(ids):
        return {"source": name, "chunks": len(chunks), "status": "already stored"}
    # Every chunk is embedded with the start of its document, which usually names the company or subject. Otherwise the few
    # chunks that happen to repeat that name come first for any question that mentions it.
    title = re.sub(r"\s+", " ", " ".join(t for _, t in parts[:2]))[:100]
    vectors = embed([f"{title} | {c['page_or_section']}\n{c['text']}" for c in chunks])
    for i in range(0, len(ids), 500):
        col.upsert(ids=ids[i:i + 500], embeddings=vectors[i:i + 500], documents=[c["text"] for c in chunks[i:i + 500]],
                   metadatas=[{"source_name": name, "source_type": kind, "page_or_section": c["page_or_section"], "chunk_id": x, "address": address,
                              "chunk_text": c["text"], "chunk_number": n, "total_chunks": len(chunks), "token_count": count_tokens(c["text"]), "char_count": len(c["text"])}
                             for n, (x, c) in enumerate(zip(ids[i:i + 500], chunks[i:i + 500]), i + 1)])
    _delete(old - set(ids))
    return {"source": name, "chunks": len(chunks), "status": "replaced" if old else "added"}


def _delete(ids) -> None:
    ids = list(ids)
    for i in range(0, len(ids), 500):
        collection().delete(ids=ids[i:i + 500])


def ingest_files(paths: list[str | Path]) -> list[dict]:
    """Reads PDF, DOCX, TXT, MD and CSV files into the database. One bad file does not stop the others."""
    out = []
    for p in map(Path, paths):
        try:
            if not p.is_file():
                raise RagError("File not found.")
            if p.suffix.lower() not in PARSERS:
                raise RagError(f"Files of type {p.suffix or 'unknown'} cannot be read. Use {', '.join(PARSERS)}.")
            out.append(_store(PARSERS[p.suffix.lower()](p.read_bytes()), p.name, "file", str(p.resolve())))
        except (RagError, OSError, subprocess.TimeoutExpired, csv.Error) as e:
            out.append({"source": str(p), "chunks": 0, "status": "failed", "error": str(e)})
    return out


def ingest_web(urls: list[str]) -> list[dict]:
    """Fetches web pages (or PDFs on the web), keeps their main text and stores it."""
    out = []
    for url in urls:
        try:
            if urlsplit(url).scheme not in ("http", "https"):
                raise RagError("Only http and https addresses can be read.")
            with requests.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; personal-rag/1.0)"}, timeout=20, stream=True) as r:
                r.raise_for_status()
                raw = b""
                for block in r.iter_content(65536):
                    raw += block
                    if len(raw) > MAX_DOWNLOAD:
                        raise RagError("That page is too large.")
                kind = r.headers.get("Content-Type", "").lower()
                charset = r.encoding if "charset" in kind else None
            if raw.startswith(b"%PDF"):
                parts = _pdf(raw)
            elif "html" in kind or raw.lstrip()[:1] == b"<":
                parts = _html(raw, charset)
            elif kind.startswith("text/"):
                parts = _plain(raw)
            else:
                raise RagError(f"That address holds {kind or 'an unknown type'}, not a page of text.")
            out.append(_store(parts, url, "web", url))
        except (RagError, requests.RequestException, subprocess.TimeoutExpired) as e:
            out.append({"source": url, "chunks": 0, "status": "failed", "error": str(e)})
    return out


# ================================================================ STAGE 2: RETRIEVAL AND ANSWERING
def retrieve_context(query: str, k: int = TOP_K, source_type: str | None = None) -> list[dict]:
    """The k stored chunks closest in meaning to the question, with their metadata and cosine similarity (1 is identical)."""
    col = collection()
    if not query.strip() or not col.count():
        return []
    r = col.query(query_embeddings=embed([QUESTION_PREFIX + query.strip()]), n_results=min(k, col.count()), where={"source_type": source_type} if source_type else None, include=["documents", "metadatas", "distances"])
    return [{"text": t, **m, "similarity": round(1 - d, 4)} for t, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def build_prompt(query: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[Source: {c['source_name']} | Location: {c['page_or_section']} | Similarity: {c['similarity']:.2f}]\n{c['text']}" for c in chunks)
    fill = {"{retrieved_chunks}": context, "{user_query}": query.strip()}
    return re.sub("|".join(map(re.escape, fill)), lambda m: fill[m[0]], PROMPT)      # in one pass, so braces inside a document change nothing


def generate_answer(query: str, k: int = TOP_K, source_type: str | None = None) -> dict:
    """Answers from the stored sources only. Returns the answer, the chunks it was given, and any citation that matches none of them."""
    chunks = retrieve_context(query, k, source_type)
    if not chunks:
        return {"question": query, "answer": f"{NOT_ENOUGH}, because nothing has been added yet.", "sources": [], "unmatched_citations": []}
    body = {"model": LLM_MODEL, "messages": [{"role": "user", "content": build_prompt(query, chunks)}], "stream": False, "think": False, "keep_alive": "15m",
            "options": {"temperature": 0.1, "num_ctx": 16384, "num_predict": 2000}}
    try:
        r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=300)
        if r.status_code == 400 and "think" in r.text:                               # some models have no thinking switch
            body.pop("think")
            r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=300)
    except requests.RequestException as e:
        raise RagError(f"The language model at {OLLAMA} could not be reached or took too long.") from e
    if r.status_code == 404:
        raise RagError(f"The language model is missing. Run: ollama pull {LLM_MODEL}")
    if not r.ok:
        raise RagError(f"The language model failed: {r.text[:200]}")
    d = r.json()
    answer = d["message"]["content"].strip() + ("\n\n(The answer was cut off at the length limit.)" if d.get("done_reason") == "length" else "")
    # models sometimes change capitals or leave out "Source:" in a citation, so names are compared without regard to case
    cited = [x for x in re.findall(r"\[([^\[\]]+)\]", answer) if x.lower().startswith("source:") or any(c["source_name"].lower() in x.lower() for c in chunks)]
    for c in chunks:
        mine = [x.lower() for x in cited if c["source_name"].lower() in x.lower()]
        alone = sum(o["source_name"] == c["source_name"] for o in chunks) == 1
        c["cited"] = bool(mine) and (alone or any(re.search(re.escape(c["page_or_section"].lower()) + r"(?!\d|-\d)", x) for x in mine))
    return {"question": query, "answer": answer, "sources": chunks, "unmatched_citations": sorted({re.sub(r"(?i)^source:\s*", "", x) for x in cited if not any(c["source_name"].lower() in x.lower() for c in chunks)})}


# ================================================================ managing what is stored
def list_sources() -> list[dict]:
    out = {}
    for m in collection().get(include=["metadatas"])["metadatas"]:
        s = out.setdefault(m["address"], {"source_name": m["source_name"], "source_type": m["source_type"], "address": m["address"], "chunks": 0})
        s["chunks"] += 1
    return sorted(out.values(), key=lambda s: s["source_name"])


def remove_source(name: str) -> int:
    """Removes a source by its file name, path or web address. The file itself is not touched. Returns how many chunks were removed."""
    ids = collection().get(where={"$or": [{"source_name": name}, {"address": name}]}, include=[])["ids"]
    _delete(ids)
    return len(ids)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")                                     # Windows terminals may not expect ₹
    ap = argparse.ArgumentParser(description="Ask questions about your own files and web pages.")
    sub = ap.add_subparsers(dest="do", required=True)
    a = sub.add_parser("add", help="add files and web addresses")
    a.add_argument("sources", nargs="+")
    q = sub.add_parser("ask", help="ask a question")
    q.add_argument("question")
    q.add_argument("-k", type=int, default=TOP_K, help=f"how many chunks to read (default {TOP_K})")
    q.add_argument("--json", action="store_true", help="print the answer with all metadata, including each chunk's full text")
    q.add_argument("--only", choices=["file", "web"], help="search only files or only web pages")
    sub.add_parser("list", help="show what is stored")
    d = sub.add_parser("remove", help="remove a source from the database")
    d.add_argument("source")
    x = ap.parse_args()
    try:
        if x.do == "add":
            web = [s for s in x.sources if re.match(r"https?://", s)]
            res = ingest_files([s for s in x.sources if s not in web]) + ingest_web(web)
            for r in res:
                print(f"{r['status']:>14}  {r['chunks']:>5} chunks  {r['source']}" + (f"\n{'':16}{r['error']}" if r.get("error") else ""))
            return int(any(r["status"] == "failed" for r in res))
        if x.do == "ask":
            r = generate_answer(x.question, max(1, x.k), x.only)
            if x.json:
                print(json.dumps(r, ensure_ascii=False, indent=2))
                return 0
            print(r["answer"], "\n\nChunks used:" if r["sources"] else "")
            for c in r["sources"]:
                print(f"  {'*' if c['cited'] else ' '} {c['similarity']:.2f}  {c['source_name']}, {c['page_or_section']}  ({c['source_type']})")
                print(f"         chunk {c['chunk_number']} of {c['total_chunks']}, about {c['token_count']} tokens, {c['char_count']:,} characters, id {c['chunk_id']}")
                print(f"         {textwrap.shorten(c['text'], 200, placeholder=' ...')}")
            if r["unmatched_citations"]:
                print("Warning: these citations match no stored source:", "; ".join(r["unmatched_citations"]))
        elif x.do == "list":
            for s in list_sources():
                print(f"{s['chunks']:>5} chunks  {s['source_type']:4}  {s['source_name']}")
        else:
            n = remove_source(x.source)
            print(f"Removed {n} chunks." if n else "No source with that name is stored.")
            return int(not n)
    except RagError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
