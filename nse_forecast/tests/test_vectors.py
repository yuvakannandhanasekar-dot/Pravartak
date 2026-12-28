"""The vector database, with a stand-in for the embedding model: likeness is the share of common words, with a few words made to mean the same."""
import math, re
import pandas as pd
import pytest
from core import agent as G, files, vectors as V

REAL = V._col; T = "ICEMAKE.NS"; NOW = pd.Timestamp("2026-12-24")
SAME = {"staff": "employees", "workers": "employees", "saplings": "trees"}


def fake(texts, timeout=0):
    out = []
    for x in texts:
        v = [0.0] * 512
        for w in set(re.findall(r"[a-z]{4,}|\d+", x.split("Query: ")[-1].lower())): v[sum(ord(c) * 31 ** i for i, c in enumerate(SAME.get(w, w))) % 512] = 1.0
        n = math.sqrt(sum(v)) or 1; out.append([a / n for a in v] if any(v) else [1.0] + v[1:])
    return out


@pytest.fixture
def db(monkeypatch, tmp_path):
    monkeypatch.setattr(V, "_col", REAL); monkeypatch.setattr(V, "embed", fake); monkeypatch.setattr(G, "NEAR", .1); monkeypatch.setattr(files, "_dir", lambda t: tmp_path / "files" / t)
    for f in (files.passages, files._index, files._others): f.cache_clear()
    p = lambda i, text: {"id": f"a-{i}", "file": "a", "source": "Annual report", "date": "2026-06-30", "weight": 1.0, "page": i, "title": "", "text": text, "kind": "text"}
    files._save(T, {"documents": [{"id": "a", "title": "Annual report", "date": "2026-06-30", "pages": 3, "blank": 0, "passages": 3}],
                    "passages": [p(1, "Ice Make had 512 employees across India"), p(2, "Ice Make planted 9,000 trees near Ahmedabad"), p(3, "Ice Make sells cold rooms and freezers")]})
    yield V
    for f in (files.passages, files._index, files._others): f.cache_clear()


def news(title, date, kind="news", text=None): return {"title": title, "text": text or title, "publisher": "Mint", "url": "https://example.com/x", "date": pd.Timestamp(date), "retrieved": NOW, "kind": kind, "origin": "web"}


def test_files_are_stored_with_their_details_and_found_by_meaning(db):
    assert db.sync(T) == 3 and db.sync(T) == 0 and db.missing(T) == ([], [])
    p, s = db.search_files("how many staff", T, 1)[0]; assert "512 employees" in p["text"] and p["page"] == 1 and 0 < s <= 1
    m = db._col("files").get(where={"symbol": T})["metadatas"][0]; assert m["title"] == "Annual report" and m["day"] == 20260630 and m["symbol"] == T
    assert db.search_files("how many staff", "TCS.NS") == []      # another company's files are never searched


def test_a_removed_file_leaves_the_database(db):
    db.sync(T); files.remove(T, "a"); assert len(db.missing(T)[1]) == 3; db.sync(T); assert db.counts()[0] == 0


def test_the_agent_uses_both_searches(db):
    db.sync(T); F = G._file_passages("how many saplings did it plant", T, G._subject("how many saplings did it plant", T), 5)
    assert F and "9,000 trees" in F[0]["text"] and F[0]["how"] in ("meaning", "both") and F[0]["page"] == 2


def test_a_question_close_to_the_files_is_let_in(db, monkeypatch):
    db.sync(T); q = "did workers number 512 across India"; monkeypatch.setattr(G, "CLOSE", .5)
    assert G.scope(q, T) == ("stock", [T]) and not G._near_files("what is 512 employees across India", T) and G.scope("who won the world cup", T)[0] == "no"


def test_web_items_are_kept_and_figures_replaced(db):
    db.keep_web(T, [news("Ice Make wins freezer order", "2026-10-01"), news("Ice Make: share price", "2026-10-01", "price", "Latest price 100")]); db.keep_web(T, [news("Ice Make: share price", "2026-12-24", "price", "Latest price 200")])
    assert db.counts()[1] == 2; x = [p["text"] for p, _ in db.search_web("share price", T)]; assert "Latest price 200" in x and "Latest price 100" not in x
    db.clear_web(); assert db.counts()[1] == 0


def test_older_news_is_added_but_old_figures_are_not(db):
    db.keep_web(T, [news("Ice Make wins freezer order", "2026-10-01"), news("Ice Make freezer order price", "2026-10-01", "price")]); fresh = [news("Ice Make opens plant", "2026-12-20")]
    L, like = G._stored("freezer order", T, fresh, [], None); assert {p["title"] for p in L} == {"Ice Make opens plant", "Ice Make wins freezer order"} and max(like.values()) > 0
    assert any(p["kind"] == "price" for p in G._stored("freezer order price", T, fresh, ["Yahoo Finance"], None)[0])


def test_nothing_after_the_limit_comes_back(db):
    db.keep_web(T, [news("Ice Make freezer order in October", "2026-10-01"), news("Ice Make freezer order in December", "2026-12-01")])
    assert [p["title"] for p, _ in db.search_web("freezer order", T, until=pd.Timestamp("2026-10-30"))] == ["Ice Make freezer order in October"]


def test_without_the_model_keyword_search_still_works(db, monkeypatch):
    def off(*a, **k): raise V.Unavailable("off")
    monkeypatch.setattr(V, "embed", off); V._question.cache_clear(); fresh = [news("Ice Make opens plant", "2026-12-20")]
    assert db.search_files("employees", T) == [] and G._stored("plant", T, fresh, [], None) == (fresh, {})
    F = G._file_passages("how many employees", T, G._subject("how many employees", T), 5); assert "512 employees" in F[0]["text"] and F[0]["how"] == "keyword"


def test_blending_puts_shared_passages_first():
    p = lambda n: {"title": "r", "page": n, "text": f"text {n}", "score": .5}; L = G._blend([p(1), p(2)], [p(2), p(3)]); assert L[0]["page"] == 2 and L[0]["how"] == "both" and {x["page"] for x in L} == {1, 2, 3}


def test_only_one_program_uses_the_database(tmp_path):
    import pathlib, subprocess, sys
    held = V._claim(str(tmp_path)); root = pathlib.Path(V.__file__).parents[1]
    code = f"import sys; sys.path.insert(0, {str(root)!r})\nfrom core import vectors as V\ntry: V._claim({str(tmp_path)!r}); print('open')\nexcept V.Unavailable: print('busy')"
    run = lambda: subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout.strip()
    assert run() == "busy"; held.close(); assert run() == "open"


def test_a_damaged_index_is_left_alone_and_made_again(db, monkeypatch):
    import time
    db.DIR.mkdir(parents=True, exist_ok=True); real, calls = db.missing, []
    def broken(t):
        calls.append(t)
        if len(calls) == 1: raise RuntimeError("Error loading hnsw index")
        return real(t)
    monkeypatch.setattr(db, "missing", broken); assert not db.ready(T); end = time.time() + 20
    while db.BUSY and time.time() < end: time.sleep(.05)
    assert db._home().name.startswith("new-") and db._home() != db.DIR and db.ready(T)
