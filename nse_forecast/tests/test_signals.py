"""What an added report does to the forecast: the right figures, small effects, and nothing from doubtful reports."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from core import assistant as A, data, files as F, pages, service as S, signals as G

T, CUT = "SUZLON.NS", "2026-10-30"
NAME = "Suzlon Energy Limited"


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "_dir", lambda t: tmp_path / t); F.passages.cache_clear(); F._index.cache_clear(); G._found.cache_clear(); yield; F.passages.cache_clear(); F._index.cache_clear(); G._found.cache_clear()


def put(t=T, first=NAME, rows=(), date="2026-10-20", title="R", i="aaaaaaaa"):
    """Stores a report as `files.add` would, without needing a PDF."""
    d = F._added(t); says = G.read(t, date, [(1, first)], [(9, r) for r in rows])
    F._save(t, {"documents": d["documents"] + [{"id": i, "title": title, "date": date, "pages": 9, "passages": 1, "says": says}], "passages": d["passages"] + [{"id": i + "-0", "file": i, "page": 1, "title": "", "text": first, "kind": "text", "source": title, "date": date, "weight": 1.0}]}); return says


PRICE = lambda t=T: float(S.params(t).s0)
GROWTH = "Revenue from operations: 31.03.2026 150.0; 31.03.2025 100.0"


@pytest.mark.parametrize("h,want", [("31.03.2026", "2026-03-31"), ("March 31, 2026", "2026-03-31"), ("2025-26", "2026-03-31"), ("FY26", "2026-03-31"), ("2026", "2026-03-31"), ("Q2FY27", "2026-09-30"), ("2QFY27", "2026-09-30"), ("Q4 FY26", "2026-03-31"), ("Sep-26", "2026-09-30"), ("30 September 2026", "2026-09-30"), ("FY27E", None), ("2024-26", None), ("39.19.2026", None), ("yoy (%)", None)])
def test_headings_are_read_as_periods(h, want): d = G._period(h); assert (d is None) if want is None else str(d.date()) == want


@pytest.mark.parametrize("text,want", [("Target Price (12-mth): Rs.966 Share Price: Rs.729", 966), ("CMP: INR720 TP: INR925 (+28%)", 925), ("Target: ₹ 2,300 (18%)", 2300), ("we raise our TP to Rs 70 from Rs 60", 70), ("Earlier target price: Rs 60. Target price: Rs 70", 70), ("target of 15% growth and capex of Rs 500 crore", None), ("we target Rs", None)])
def test_target_prices_are_found(text, want): t = G.read(T, CUT, [(1, f"{NAME} {text}")], [])["target"]; assert (t["price"] if t else None) == want


def test_sales_growth_uses_the_newest_period_against_the_year_before():
    s = lambda *r: G.read(T, CUT, [(1, NAME)], [(4, x) for x in r])["sales"]
    x = s("Total income: 31.03.2026 500; 31.03.2025 100", GROWTH); assert x["growth"] == pytest.approx(.5) and x["page"] == 4      # sales come before total income
    assert s("1. Revenue from operations: 30.09.2026 120; 30.06.2026 300; 30.09.2025 100; 31.03.2026 999")["growth"] == pytest.approx(.2)      # a quarter against the same quarter
    assert s("Revenue: FY25 100; FY26 110; FY27E 200")["growth"] == pytest.approx(.1)
    for bad in ("Revenue from operations: columns not identified, 150 | 100", "Total income tax: 31.03.2026 5; 31.03.2025 1", "Revenue: 31.03.2026 150; 30.06.2025 100", "Revenue: 31.03.2027 150; 31.03.2026 100"): assert s(bad) is None, bad


def test_a_target_moves_the_forecast_but_only_a_little():
    put(first=f"{NAME} Target price: Rs {PRICE() * 1.4:.2f}"); v = G.view(T); assert 0 < v["by_target"] < .1 and 0 < v["weight"] < .25 and v["by_sales"] == 0
    on, off = (np.median(S.run(T, "2027-10-29", n=1000, use_files=u)["all"][:, -1]) for u in (True, False)); assert np.log(on / off) == pytest.approx(v["shift"], abs=.02) and on > off
    put(first=f"{NAME} Target price: Rs {PRICE() * .8:.2f}", i="bbbbbbbb"); assert G.view(T)["by_target"] < v["by_target"]


def test_sales_growth_moves_it_by_the_measured_amount_and_no_more():
    put(rows=[GROWTH]); v, k = G.view(T), G.link(); assert v["by_sales"] == pytest.approx(k["sales_slope"] * (.5 - k["typical_growth"])) and 0 < v["by_sales"] < .01
    put(rows=["Revenue from operations: 30.09.2026 99999; 30.09.2025 1"], i="bbbbbbbb"); assert G.view(T)["by_sales"] <= k["sales_slope"]      # an absurd figure is capped
    r = S.run(T, "2028-06-30", n=500); assert r["added"]["shift"] == G.view(T)["shift"]


def test_the_effect_stops_after_twelve_months():
    put(first=f"{NAME} Target price: Rs {PRICE() * 1.4:.2f}"); a, b = (S.run(T, "2028-06-30", n=500, use_files=u)["sims"]["GBM"] for u in (True, False)); d = np.log(np.median(a, 0) / np.median(b, 0)); assert d[252] == pytest.approx(G.view(T)["shift"], abs=1e-3) and np.allclose(d[252:], d[252], atol=1e-3)


@pytest.mark.parametrize("k,why", [
    (dict(first="Some Other Company Limited Target price: Rs 50", rows=[GROWTH]), "not named"),
    (dict(first=f"{NAME} 21 July 2025 Target price: Rs 50"), "more than six months"),      # dated October by the user, but printed in July 2025
    (dict(first=f"{NAME} Target price: Rs 5,000"), "does not fit"),
    (dict(rows=["Revenue from operations: 31.03.2024 150.0; 31.03.2023 100.0"]), "out of date"),
    (dict(), "No target price"),
])
def test_doubtful_reports_change_nothing_and_say_why(k, why):
    put(**k); assert G.view(T) is None and why in " ".join(G.reports(T)[0]["notes"])
    a, b = S.run(T, "2027-03-31", n=300), S.run(T, "2027-03-31", n=300, use_files=False); assert np.array_equal(a["all"], b["all"]) and a["added"] is None


def test_a_report_can_be_switched_off_and_on_and_removed():
    put(rows=[GROWTH]); s = G.state(T); assert G.view(T); F.use_in_forecast(T, "aaaaaaaa", False); assert G.view(T) is None and G.state(T) != s and not G.reports(T)[0]["on"]
    F.use_in_forecast(T, "aaaaaaaa", True); assert G.view(T); F.remove(T, "aaaaaaaa"); assert G.view(T) is None and G.reports(T) == []


def test_the_same_results_count_once():
    put(rows=[GROWTH]); one = G.view(T)["by_sales"]; put(rows=[GROWTH], i="bbbbbbbb"); assert G.view(T)["by_sales"] == one and "only one is counted" in " ".join(n for r in G.reports(T) for n in r["notes"])


def test_reports_stored_before_this_existed_are_read_too():
    put(first=f"{NAME} Target price: Rs {PRICE() * 1.2:.2f}"); f = F._dir(T) / "added.json"; d = json.loads(f.read_text(encoding="utf-8")); d["documents"][0].pop("says"); F._save(T, d); G._found.cache_clear(); assert G.view(T)["targets"]


def test_one_company_does_not_affect_another(): put(rows=[GROWTH]); assert G.view("INFY.NS") is None


def test_the_assistant_says_what_the_report_did():
    put(rows=[GROWTH]); now = pd.Timestamp("2026-12-28"); f, w, n = __import__("core.agent", fromlist=["x"]).app_pages("What could SUZLON be worth in 6 months?", T, [], now)
    x = pages.find(f, w, n, T, now, False)[0]["text"]; assert "sales growth of +50.0%" in x and "page 9" in x
    assert "+50.0%" in A.forecast("SUZLON", "2027-03-31")["added_reports_effect"]


def test_rows_with_note_and_serial_numbers_keep_their_headings():
    t = "Particulars      Note No.      31.03.2026      31.03.2025\nI      Revenue from operations      25      1,500.00      1,000.00\n"
    assert F._tables(t) == ["Revenue from operations: 31.03.2026 1,500.00; 31.03.2025 1,000.00"]


@pytest.mark.skipif(not F.has(F.TICKER), reason="HDFC Bank's files are not in this copy")
def test_hdfc_bank_keeps_its_brokers_and_takes_a_new_one():
    a = F.view(F.TICKER); put(F.TICKER, first="HDFC Bank 25 October 2026 Target price: Rs 1,100", title="New broker", date="2026-10-25"); r = S.run(F.TICKER, "2027-10-29", n=300)
    assert len(r["files"]["now"]) == len(a["now"]) + 1 and r["files"]["shift"] > a["shift"] and r["added"] is None
    put(F.TICKER, first="HDFC Bank 19 October 2026 Target price: Rs.966", i="bbbbbbbb"); assert "already counted" in " ".join(G.reports(F.TICKER)[1]["notes"])


def test_the_pages_show_it(monkeypatch):
    from streamlit.testing.v1 import AppTest
    put(first=f"{NAME} Target price: Rs {PRICE() * 1.3:.2f}", rows=[GROWTH], title="Broker note"); app = str(Path(__file__).resolve().parents[1] / "app.py")
    a = AppTest.from_file(app, default_timeout=60); a.query_params["stock"] = f"SUZLON: {data.companies().Name[T]}"; a.session_state["stock"] = T; a.run()
    assert not a.exception, [e.message for e in a.exception]
    m = " ".join(x.value for x in a.markdown); assert "With the reports" in m and "Broker note" in m and any(x.label == "Include the company's reports" for x in a.toggle)
    a.switch_page("app_pages/company.py").run(); assert not a.exception, [e.message for e in a.exception]
    assert "In the forecast: a target price" in " ".join(c.value for c in a.caption); [x for x in a.toggle if x.label == "Use in the forecast"][0].set_value(False).run()
    assert not a.exception and G.view(T) is None and "Switched off" in " ".join(c.value for c in a.caption)
