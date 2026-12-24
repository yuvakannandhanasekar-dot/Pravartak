"""Reports of up to 2,000 pages: reading, searching, single pages, summaries and the limit."""
import json, random, time
import pytest
from core import assistant as A, company as C, files, qwen as Q
from tests.test_company import NOW

pytestmark = pytest.mark.skipif(not C.has("TCS.NS"), reason="company data has not been downloaded")
FACT = "The Kochi delivery centre opened with 4,310 seats on 14 August 2026 after the board approved it."
WORDS = "revenue growth margin client contract cloud attrition region audit committee director policy risk currency lease dividend segment demand order pipeline training safety energy supplier tax goodwill cash treasury interest".split()


def book(pages, facts={}, blank=()):
    """A PDF with different sentences and a table on every page."""
    r = random.Random(1); o = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count %d/Kids[%s]>>" % (pages, b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(pages))), b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    for p in range(1, pages + 1):
        s = ["BT /F1 9 Tf 12 TL 40 800 Td"] + [f"({x}) Tj T* T*" for x in [f"Tata Consultancy Services report on page {p} of the long filing"] + ([facts[p]] if p in facts else []) + [" ".join(r.choices(WORDS, k=14)) for _ in range(3)]] + ["ET"]
        for k, row in enumerate([("Particulars", "FY24", "FY25", "FY26"), (f"Cost line {p}", r.randint(100, 999), r.randint(100, 999), r.randint(100, 999))]): s += [f"BT /F1 9 Tf {40 + 130 * i} {300 - 14 * k} Td ({v}) Tj ET" for i, v in enumerate(row)]
        b = b"" if p in blank else "\n".join(s).encode(); o += [b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Resources<</Font<</F1 3 0 R>>>>/Contents %d 0 R>>" % (len(o) + 2), b"<</Length %d>>stream\n%s\nendstream" % (len(b), b)]
    out, at = bytearray(b"%PDF-1.4\n"), []
    for i, x in enumerate(o, 1): at.append(len(out)); out += b"%d 0 obj%sendobj\n" % (i, x if x.endswith(b">>") else x + b"\n")
    x = len(out); return bytes(out + b"xref\n0 %d\n0000000000 65535 f \n" % (len(o) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at) + b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(o) + 1, x))


def clear(): files.passages.cache_clear(); files._index.cache_clear()


@pytest.fixture(scope="module")
def added(tmp_path_factory):
    d = tmp_path_factory.mktemp("files"); m = pytest.MonkeyPatch(); m.setattr(files, "_dir", lambda t: d / t); clear()
    yield files.add("TCS.NS", book(2000, {1873: FACT}, blank=(700,)), "Annual report", "2026-06-30"), d
    m.undo(); clear()


def test_all_2000_pages_are_read(added):
    r, _ = added; assert r["pages"] == 2000 and r["blank"] == 1 and {p["page"] for p in files.passages("TCS.NS")} == set(range(1, 2001)) - {700}


def test_a_fact_near_the_end_is_found(added):
    top = files.search("how many seats does the Kochi delivery centre have", 4, "TCS.NS")[0]; assert top["page"] == 1873 and "4,310" in top["text"]
    q = "how many seats does the Kochi delivery centre have"; assert files.covers(q, "TCS.NS") and "4,310" in A.offline(q, NOW, "TCS.NS")[0]
    assert not files.covers(q, "INFY.NS") and not files.covers("what will the price be in 3 months", "TCS.NS")


@pytest.mark.parametrize("q", ["what does page 1873 say", "read page 1,873 of the annual report", "TCS annual report page no. 1873"])
def test_one_page(added, q):
    r = C.lookup("TCS.NS", q); assert {p["source"].split("page ")[-1] for p in r["passages"]} == {"1873"} and "4,310" in json.dumps(r) and "FY26" in json.dumps(r) and "accounts" not in r
    assert "4,310" in A.offline(q, NOW, "TCS.NS")[0]


def test_page_industries_is_still_a_company(added):
    assert A._about("what is the revenue of Page Industries", "TCS.NS")[0] == "PAGEIND.NS" and A._about("what does page 12 say", "TCS.NS") == []


def test_page_ranges_and_missing_pages(added):
    r = files.direct("pages 1872 to 1874", "TCS.NS"); assert {p["page"] for p in r["passages"]} == {1872, 1873, 1874}
    r = files.direct("read pages 1 to 900", "TCS.NS"); assert sum(len(p["text"]) for p in r["passages"]) <= 12000 and r["note"].startswith("Only")
    assert "2,000 pages" in A.offline("what is on page 2400", NOW, "TCS.NS")[0] and "blank" in A.offline("what is on page 700", NOW, "TCS.NS")[0]


def test_a_summary_covers_the_whole_length(added):
    r = files.direct("summarise the annual report", "TCS.NS"); p = [x["page"] for x in r["passages"]]; assert len(p) == 10 and p == sorted(p) and p[0] <= 200 and p[-1] > 1800 and "selected" in r["note"]


def test_the_word_index_is_kept(added):
    r, d = added; f = d / "TCS.NS" / f"{r['id']}.words.json"; assert f.exists(); full = files._index("TCS.NS"); clear(); t = time.time(); again = files._index("TCS.NS"); assert again[0] == full[0] and time.time() - t < 5
    f.write_text("broken"); clear(); assert files._index("TCS.NS")[0] == full[0]


def test_qwen_gets_the_page(added, monkeypatch):
    got = []; monkeypatch.setattr(Q, "_chat", lambda model, msgs, *a: got.append(msgs[-1]["content"]) or {"calls": [], "text": "It has 4,310 seats [1].", "done": "stop", "thought": ""})
    from core import agent
    r = agent.ask("m", "what does page 1873 say", "TCS.NS", today="2026-12-24"); assert "4,310" in r["answer"] and "Kochi" in got[0] and r["sources"][0]["page"] == 1873 and r["details"]["web_items_read"] == 0


def test_the_limit_is_explained(added):
    for q in ("how many pages can a pdf have", "how large a file can it read"): assert "2,000 pages" in A.offline(q, NOW, "TCS.NS")[0]
    assert A._about("what is the revenue of Infosys", "TCS.NS")[0] == "INFY.NS"


def test_longer_than_the_limit(added):
    with pytest.raises(ValueError, match="2,001 pages"): files.add("TCS.NS", book(2001), "Too long", "2026-06-30")


def test_removing_clears_the_index(added):
    d = added[1]; r = files.add("INFY.NS", book(3), "Short", "2026-06-30"); f = d / "INFY.NS" / f"{r['id']}.words.json"; assert f.exists(); files.remove("INFY.NS", r["id"]); assert not f.exists()
    assert files.direct("what does page 2 say", "INFY.NS") is None


def test_the_server_accepts_files_as_large_as_the_page_says():
    import tomllib
    from pathlib import Path
    c = tomllib.loads((Path(files.__file__).parents[1] / ".streamlit" / "config.toml").read_text(encoding="utf-8")); assert c["server"]["maxUploadSize"] == files.MAX_MB


@pytest.mark.skipif(not files.has(files.TICKER), reason="the supplied files are not in this copy")
def test_long_reports_do_not_crowd_out_the_supplied_files(added):
    q = "Is there any lawsuit against HDFC Bank?"; before = [p["id"] for p in files.search(q)]
    r = files.add(files.TICKER, book(400, {200: "A lawsuit against the exchange was heard, and a second lawsuit against its members was closed."}), "Exchange report", "2026-10-01")
    try:
        after = files.search(q); assert [p["id"] for p in after][:len(before)] == before and any(p["file"] == r["id"] for p in after)
    finally: files.remove(files.TICKER, r["id"])


def test_an_old_company_name_beats_the_open_stock_report(added):
    assert A._about("score sheet of zomato on 5 may 2022", "TCS.NS")[0] == "ETERNAL.NS"


def test_a_rupee_sign_read_as_a_letter_is_put_right():
    f = lambda s: files.RUPEE.sub("₹", s)
    assert f("H1,316.18 crore, J31,05,250 crore, H2.50 per share, H9 crore") == "₹1,316.18 crore, ₹31,05,250 crore, ₹2.50 per share, ₹9 crore" and f("` 3 lakh, `95,168.7 crore") == "₹3 lakh, ₹95,168.7 crore"
    assert all(f(s) == s for s in ("H1 FY26", "H2 2025", "in H1, profit", "SCH1,200", "J1 visa"))


def test_a_report_about_someone_else_gives_way(monkeypatch, tmp_path):
    monkeypatch.setattr(files, "_dir", lambda t: tmp_path / t); clear(); files._others.cache_clear(); t = "ICEMAKE.NS"
    P = lambda i, name, text, n: [{"page": k + 1, "title": "", "text": text.format(k=k), "kind": "text", "id": f"{i}-{k}", "file": i, "source": name, "date": "2026-07-01", "weight": 1.0} for k in range(n)]
    D = lambda i, name, n: {"id": i, "title": name, "date": "2026-07-01", "pages": n, "blank": 0, "passages": n, "names_company": True}
    files._save(t, {"documents": [D("aaaaaaaa", "Exchange_Annual_Report_FY26", 90), D("bbbbbbbb", "ICE_IR26", 80)],
                    "passages": P("aaaaaaaa", "Exchange_Annual_Report_FY26", "The exchange spent money on charity projects in villages, part {k}.", 90) + P("bbbbbbbb", "ICE_IR26", "Ice Make spent money on charity projects in villages and schools, part {k}.", 80)})
    assert files.search("money spent on charity projects", 3, t)[0]["file"] == "bbbbbbbb"
    assert all("ICE_IR26" in files.direct(q, t)["report"] for q in ("summary of the annual report", "give me a summary of ICE_IR26", "what does page 3 of the integrated report say"))
    assert files._cited("what were total sales in the integrated annual report 2025-26", t)[1].split() == ["what", "were", "total", "sales"]
    assert {p["file"] for p in files.search("charity projects according to ICE_IR26", 5, t)[:5]} == {"bbbbbbbb"}
    assert files._beside("Profit after tax: ₹74,671.30 crore", files.words("net profit")) and not files._beside("Profit is discussed below. The bank opened many offices in the year and spent ₹5 crore", files.words("net profit"))
    assert "Exchange" in files.direct("summary of the exchange annual report", t)["report"]
    clear(); files._others.cache_clear()
