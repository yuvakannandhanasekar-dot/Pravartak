"""The vector database: every passage of the user's files, and every web item the agent has read, stored by meaning.

A small model in Ollama (qwen3-embedding, on this computer) turns each passage into 1,024 numbers. ChromaDB keeps them in data/vectors with the passage's details:
company, title, page, date, publisher, link and kind. A question is turned into numbers the same way, and the passages closest to it are returned.
Nothing here is trained. If Ollama is not running, every function gives nothing back, and the agent uses keyword search alone."""
from __future__ import annotations
import hashlib, json, os, re, threading, time, urllib.request
from functools import lru_cache
import pandas as pd
from core import data, files, qwen, trace

MODEL = "qwen3-embedding:0.6b"
DIR = data.DATA / "vectors"
BATCH = 64
FIRST = .1      # chosen on the questions in tests/file_questions.py
ASK = "Instruct: Given a question about a company listed on India's stock exchange, retrieve passages that answer it\nQuery: "
BUSY: dict[str, tuple[int, int]] = {}      # companies whose files are being added now: (done, all)
_lock = threading.Lock()
_HELD: list = []      # open lock files


class Unavailable(Exception):
    """The embedding model or the database cannot be used just now."""


def embed(texts: list[str], timeout: float = 60) -> list[list[float]]:
    body = {"model": MODEL, "input": texts, "truncate": True, "keep_alive": "15m"}
    try:
        with urllib.request.urlopen(urllib.request.Request(qwen.BASE + "/api/embed", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout) as r: out = json.load(r)["embeddings"]
    except (OSError, ValueError, KeyError) as e: raise Unavailable("The embedding model could not be reached") from e
    if len(out) != len(texts): raise Unavailable("The embedding model returned too few results")
    return out


@lru_cache(256)
def _question(q: str) -> tuple:
    with trace.step("Turned the question into numbers") as s: v = tuple(embed([ASK + q], 20)[0]); s["note"] = f"{len(v):,} numbers, with {MODEL}"; return v


def _claim(path: str):
    """Lets one program at a time use the database. ChromaDB is not made for two, which can damage it. The claim ends with the program."""
    os.makedirs(path, exist_ok=True); f = open(os.path.join(path, "in_use.lock"), "a+b")
    try:
        if os.name == "nt": import msvcrt; f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else: import fcntl; fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e: f.close(); raise Unavailable("Another program is using the vector database") from e
    return f


@lru_cache(4)
def _client(path: str):
    import chromadb
    _HELD.append(_claim(path))
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def _home():
    f = DIR / "current.txt"; return DIR / f.read_text().strip() if f.exists() else DIR


def _col(name: str):
    try: return _client(str(_home())).get_or_create_collection(f"{name}-{MODEL.replace(':', '-')}", embedding_function=None, configuration={"hnsw": {"space": "cosine"}})
    except Unavailable: raise
    except Exception as e: raise Unavailable("The vector database could not be opened") from e


def _id(*x) -> str: return hashlib.md5("|".join(map(str, x)).encode()).hexdigest()
def _day(d) -> int: return 0 if d is None or pd.isna(d) else int(f"{pd.Timestamp(d):%Y%m%d}")


# ---------- the user's files ----------

def _passages(t: str) -> dict[str, dict]: return {_id(t, p["file"], p["source"], p["page"], p["title"], p["text"]): p for p in files.passages(t)}


def missing(t: str) -> tuple[list[str], list[str]]:
    """Passages of a company's files that are not in the database yet, and entries whose file has been removed."""
    want, have = _passages(t), set(_col("files").get(where={"symbol": t}, include=[])["ids"])
    return [i for i in want if i not in have], [i for i in have if i not in want]


def sync(t: str, on_step=lambda done, all: None) -> int:
    """Brings the database in line with a company's files. It can be stopped and run again. Returns how many passages were added."""
    with _lock:
        new, gone = missing(t); C, P = _col("files"), _passages(t)
        for i in range(0, len(gone), 500): C.delete(ids=gone[i:i + 500])
        try:
            for i in range(0, len(new), BATCH):
                BUSY[t] = (i, len(new)); on_step(i, len(new)); ids = new[i:i + BATCH]; L = [P[x] for x in ids]
                C.upsert(ids=ids, embeddings=embed([f"{p['source']}. {p['title']}\n{p['text']}" for p in L], 120), documents=[p["text"] for p in L],
                         metadatas=[{"symbol": t, "file": p["file"], "title": p["source"], "page": p["page"] or 0, "day": _day(p["date"]), "kind": p["kind"]} for p in L])
        finally: BUSY.pop(t, None)
    return len(new)


def _repair(e: Exception) -> bool:
    """If the index is damaged, which can happen when two programs write to it at once, a new database is started in a folder of its own. It holds only copies, so it is filled again from the files.
    The damaged one is not touched: working on it can use up all of the computer's memory."""
    if not re.search(r"hnsw|segment reader|compactor", str(e), re.I): return False
    try: (DIR / "current.txt").write_text(f"new-{time.time_ns()}"); return True
    except OSError: return False


def ready(t: str) -> bool:
    """Are all of a company's files in the database? If not, they are added in the background, and keyword search is used meanwhile."""
    try: new, gone = missing(t)
    except Unavailable: return False
    except Exception as e:
        if not _repair(e): return False
        try: new, gone = missing(t)
        except Exception: return False
    if not (new or gone): return True
    if t not in BUSY:
        BUSY[t] = (0, len(new)); threading.Thread(target=_quietly, args=(t,), daemon=True).start()
    return False


def _quietly(t: str) -> None:
    try: sync(t)
    except Exception: BUSY.pop(t, None)


def search_files(q: str, t: str, k: int = 8, skip=()) -> list[tuple[dict, float]]:
    if not files.passages(t): return []
    with trace.step("Searched your files by meaning") as s:
        out = _nearest(q, t, k, skip); s["note"] = f"{t[:-3]}: {len(out)} passages, likeness {min(x for _, x in out):.2f} to {max(x for _, x in out):.2f}. Searched for: {q}" if out else f"{t[:-3]}: nothing, or the vector database could not be used"; return out


def _nearest(q: str, t: str, k: int, skip) -> list[tuple[dict, float]]:
    """The passages of a company's files closest in meaning to a question, with a likeness from 0 to 1.

    `skip` holds the ids of added files to leave out. Files that were checked by hand get a head start, as in keyword search: otherwise thousands of passages from long reports crowd them out."""
    try:
        P, added, out = _passages(t), [d["id"] for d in files.documents(t)], []; read = [i for i in added if i not in skip]
        for rule, L, first in ([("$nin", added, FIRST)] if added else [(None, [], 0.0)]) + ([("$in", read, 0.0)] if read else []):
            w = {"symbol": t} if rule is None else {"$and": [{"symbol": t}, {"file": {rule: L}}]}
            r = _col("files").query(query_embeddings=[list(_question(q))], n_results=k, where=w, include=["distances"])
            out += [(1 - d + first, P[i], 1 - d) for i, d in zip(r["ids"][0], r["distances"][0]) if i in P]
    except Exception: return []
    return [(p, s) for _, p, s in sorted(out, key=lambda x: -x[0])[:k]]


# ---------- the web ----------

def keep_web(t: str | None, items: list[dict]) -> None:
    """Stores what was just read. A page of figures replaces its earlier copy; news is kept."""
    C = _col("web"); D = {}
    for p in items: D[_id(t, p["kind"], p["title"], "" if p["kind"] not in ("news", "filing", "dated") else _day(p["date"]))] = p
    have = set(C.get(ids=list(D), include=[])["ids"]) if D else set(); news = [i for i in D if i not in have or D[i]["kind"] not in ("news", "filing")]
    for n in range(0, len(news), 64):
        ids = news[n:n + 64]; L = [D[i] for i in ids]
        C.upsert(ids=ids, embeddings=embed([p["title"] if p["text"] == p["title"] else f"{p['title']}\n{p['text']}" for p in L], 30), documents=[p["text"] for p in L],
                 metadatas=[{"symbol": t or "", "title": p["title"], "publisher": p["publisher"], "url": p["url"] or "", "date": "" if p["date"] is None or pd.isna(p["date"]) else str(p["date"]), "day": _day(p["date"]), "kind": p["kind"], "read": str(p["retrieved"])} for p in L])


def search_web(q: str, t: str | None, k: int = 25, until=None) -> list[tuple[dict, float]]:
    """Stored web items about a company (or, without one, about shares in general) closest in meaning to a question."""
    w = [{"symbol": t or ""}] + ([{"day": {"$lte": _day(until)}}, {"day": {"$gt": 0}}] if until is not None else [])
    try: r = _col("web").query(query_embeddings=[list(_question(q))], n_results=k, where={"$and": w} if len(w) > 1 else w[0], include=["distances", "documents", "metadatas"])
    except Exception: return []
    return [({"title": m["title"], "text": x, "publisher": m["publisher"], "url": m["url"], "date": pd.Timestamp(m["date"]) if m["date"] else None, "retrieved": pd.Timestamp(m["read"]), "kind": m["kind"], "origin": "web"}, 1 - d)
            for m, x, d in zip(r["metadatas"][0], r["documents"][0], r["distances"][0])]


def clear_web() -> None:
    C = _col("web"); ids = C.get(include=[])["ids"]
    for i in range(0, len(ids), 500): C.delete(ids=ids[i:i + 500])


def opened() -> bool: return _client.cache_info().currsize > 0


def warm() -> None:
    """Opens the database and loads the model, which together can take 20 seconds the first time."""
    counts()
    try: _question("latest results")
    except Unavailable: pass


def counts() -> tuple[int, int] | None:
    try: return _col("files").count(), _col("web").count()
    except Exception: return None


if __name__ == "__main__":      # python -m core.vectors: adds every company's files
    began = time.time()
    for d in sorted((data.DATA / "files").iterdir()):
        if d.is_dir(): print(d.name, sync(d.name + ".NS", lambda a, b: a % 1280 or print(f"  {a:,} of {b:,}, {time.time() - began:.0f} s", flush=True)), "added", flush=True)
    print(counts(), f"{time.time() - began:.0f} s")
