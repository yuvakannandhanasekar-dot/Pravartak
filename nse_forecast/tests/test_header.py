"""Reports are filed under the company named in their header."""
import random
import pandas as pd
import pytest
from core import agent, data, files, header, signals
from tests.test_company import PAGE, folder, pdf      # noqa: F401  (folder is a fixture)

NOTE = "The bank reported higher net interest income in the quarter, helped by steady loan growth and lower provisions than expected."


@pytest.mark.parametrize("page,file,want", [
    ("ICICI Bank Ltd\nResilient margins, healthy performance\nWe value ICICI Bank ahead of HDFC Bank and Axis Bank.\nMotilal Oswal Financial Services", "a.pdf", "ICICIBANK.NS"),
    ("DETAILED STOCK REPORT\nICICI BANK (ICICIBANK-IN)\nPeers: HDFC Bank Limited, Axis Bank Limited, State Bank of India", "a.pdf", "ICICIBANK.NS"),
    ("Q1 result update\nMargins held up well in the quarter.", "ICICI_Bank_Ltd_Q1_FY_27.pdf", "ICICIBANK.NS"),
    ("Q1 result update\nMargins held up well in the quarter.", "idirect_hdfcbank_q1fy26.pdf", "HDFCBANK.NS"),
    ("Tata Consultancy Services Limited\nTo, BSE Limited, Dalal Street, Mumbai\nNational Stock Exchange of India Limited\nSymbol: TCS\nOutcome of board meeting", "a.pdf", "TCS.NS"),
    ("ICICI Lombard General Insurance Company Limited\nAnnual report\nPromoter: ICICI Bank Limited", "a.pdf", "ICICIGI.NS"),
    ("Notes on margins and growth\nLenders did well this quarter.", "scan0001.pdf", None),
    ("ICICI Bank Limited and HDFC Bank Limited compared", "a.pdf", None),
])
def test_the_header_decides(page, file, want): assert header.whose([page], file)["symbol"] == want


def test_a_company_that_is_not_listed_goes_to_its_owner():
    a = header.whose(["ICICI SECURITIES LIMITED\n31st Annual Report", "The Company is a wholly-owned subsidiary of ICICI Bank Limited."]); assert a == {"symbol": "ICICIBANK.NS", "name": "ICICI Securities Limited", "listed": False}
    b = header.whose(["INNOVATIVE TYRES & TUBES LIMITED\n30th ANNUAL REPORT", "Auditors and bankers: State Bank of India"]); assert b["symbol"] is None and b["name"].startswith("Innovative")


def test_every_kind_of_name_is_read():
    """A cover page for 300 companies picked at random. Unclear is allowed now and then; the wrong company hardly ever is."""
    c = data.companies(); T = random.Random(1).sample(list(c.index), 300); got = [header.whose([f"{c.Name[t]}\nAnnual Report 2025-26\nBankers: HDFC Bank Limited\nRegistrar: KFin Technologies Limited", f"{c.Name[t]}\nBoard's report"], "report.pdf")["symbol"] for t in T]
    wrong = [(t, g) for t, g in zip(T, got) if g and g != t and c.Name[g].lower() != c.Name[t].lower()]; right = sum(g == t for t, g in zip(T, got)); print(right, wrong)
    assert len(wrong) <= 2 and right >= 280


def test_dates():
    d = header.dated; assert d("Report Date: 2026-Dec-27") == d("Date: 27th December 2026") == d("dated December 27, 2026") == pd.Timestamp("2026-12-27") and d("The meeting is on 15 November 2026") is None


def test_an_added_report_goes_to_the_named_company(folder):
    r = files.add("HDFCBANK.NS", pdf(["ICICI Bank Limited", "", NOTE, NOTE, "The order book reached 777 crore rupees for ICICI Bank in the quarter."]), "Q1 update", "2026-10-01", "x.pdf")
    assert r["ticker"] == "ICICIBANK.NS" and r["filed_by"] == "header" and r["title"] == "ICICI Bank Limited: Q1 update" and "about" not in r and not files.documents("HDFCBANK.NS")
    assert "777 crore" in files.search("order book", ticker="ICICIBANK.NS")[0]["text"]
    k = files.add("HDFCBANK.NS", pdf(PAGE), "Kept", "2026-10-01"); assert k["ticker"] == "HDFCBANK.NS"      # without a file name the choice stands
    u = files.add("TCS.NS", pdf([NOTE, NOTE, NOTE]), "No name", "2026-10-01", "scan.pdf"); assert u["ticker"] == "TCS.NS" and u["filed_by"] == "choice"
    with pytest.raises(ValueError, match="27 December 2026"): files.add("TCS.NS", pdf(["Report Date: 2026-Dec-27", NOTE, NOTE, NOTE]), "Late", "2026-10-01", "x.pdf")


def test_moving_a_report(folder):
    r = files.add("HDFCBANK.NS", pdf(["ICICI Bank Limited", NOTE, "Target price: Rs. 1,672", NOTE, NOTE]), "Update", "2026-10-30"); n = r["passages"]
    m = files.move("HDFCBANK.NS", r["id"], "ICICIBANK.NS", date="2026-07-19"); assert m["date"] == "2026-07-19" and m["says"]["own"] and not files.documents("HDFCBANK.NS")
    P = files.passages("ICICIBANK.NS"); assert len(P) == n and {p["date"] for p in P} == {"2026-07-19"}
    with pytest.raises(ValueError, match="already"): files.move("ICICIBANK.NS", r["id"], "ICICIBANK.NS")


def test_a_group_companys_report(folder):
    r = files.add("HDFCBANK.NS", pdf(["ICICI SECURITIES LIMITED", "31st Annual Report", NOTE, "The Company is a wholly-owned subsidiary of ICICI Bank Limited.", "ICICI Securities has 4,444 branches and partners across the country in this year."]), "AR", "2026-10-01", "x.pdf")
    assert r["ticker"] == "ICICIBANK.NS" and r["about"] == "ICICI Securities Limited" and r["title"].startswith("ICICI Securities Limited")
    s = signals.reports("ICICIBANK.NS")[0]; assert not s["own"] and "not ICICI Bank Limited itself" in s["notes"][0] and signals.view("ICICIBANK.NS") is None
    assert agent.scope("what does the ICICI Securities annual report say about branches", "HDFCBANK.NS") == ("stock", ["ICICIBANK.NS"]) and agent.scope("ICICI results", "HDFCBANK.NS")[1] == ["ICICIBANK.NS"]
    assert agent.scope("what is ICICI Securities' target price", "HDFCBANK.NS")[1] == ["HDFCBANK.NS"]      # the broker's view of the open stock


def test_the_page_files_it_and_says_so(folder):
    import pathlib
    s = (pathlib.Path(files.__file__).parents[1] / "app_pages" / "company.py").read_text(encoding="utf-8"); assert "up.name if auto else None" in s and "It is filed under" in s


def test_a_report_after_the_cutoff_is_not_in_the_forecast(folder):
    r = files.add("HDFCBANK.NS", pdf(["ICICI Bank Limited", NOTE, "Target price: Rs. 1,672", NOTE, NOTE]), "Update", "2026-10-30"); files.move("HDFCBANK.NS", r["id"], "ICICIBANK.NS", date="2026-12-27")
    assert "after 30 October 2026" in signals.reports("ICICIBANK.NS")[0]["notes"][0] and signals.view("ICICIBANK.NS") is None


def test_all_reports_of_a_group_company_are_searched(folder):
    own = ["ICICI SECURITIES LIMITED", "The Company is a wholly-owned subsidiary of ICICI Bank Limited.", NOTE, NOTE]
    files.add("TCS.NS", pdf(own + ["Total revenue from operations of the company was 5,888 crore rupees in the year to March 2026."]), "Annual report", "2026-10-01", "a.pdf"); files.add("TCS.NS", pdf(own + ["The registered office of the company is in Mumbai."]), "Annual return", "2026-10-02", "b.pdf")
    assert any("5,888" in p["text"] for p in files.search("What was ICICI Securities' revenue in FY2026?", ticker="ICICIBANK.NS"))


def test_a_page_comes_with_its_figures(folder):
    files.add("TCS.NS", pdf(PAGE), "Call", "2026-10-15"); text = next(p for p in files.passages("TCS.NS") if p["kind"] == "text")
    a = agent._with_rows([{"title": "Call", "page": 1, "text": text["text"]}], "freezers sales in Q2 FY27", "TCS.NS")[0]["text"]; assert "Freezers: Q1 FY27 22.4; Q2 FY27 25.1" in a and "Cold rooms" not in a


def test_units():
    u = files.unit; assert u("Results Review\nRs Bn   Q1FY27") == u("(₹ in billion)") == "₹ billion" and u("(` million)") == "₹ million" and u("H in crore") == u("(₹ crore)") == u("Amounts in crore") == "₹ crore"
    assert u("₹ in '000s") == u("(₹ in thousands)") == u("₹ ’000") == u("(C in ‘000)") == "₹ thousand" and u("(C crore)") == "₹ crore"
    assert u("Profit was ₹ 1,700 this year") == "" and u("(₹ crore) and (₹ million)") == ""
    P = [{"title": "R", "text": "Net Interest Income: Q1FY27 244\n(Amounts of money in this table are in ₹ billion.)"}, {"title": "S", "text": "PAT of Rs. 148.0bn, loans of ₹1,000 crore"}]
    assert agent._wrong_units("NII was ₹244 crore [1]", P) == ["244 crore"] and not agent._wrong_units("NII was ₹244 billion [1], PAT ₹148 billion [2] and loans ₹1,000 crore [2]", P)


def test_a_table_carries_its_unit(folder):
    files.add("TCS.NS", pdf(PAGE), "Call", "2026-10-15"); p = next(p for p in files.passages("TCS.NS") if p["kind"] == "table"); assert p["unit"] == "₹ crore" and "in ₹ crore" in files.with_unit(p)


def test_a_subsidiarys_figures_are_not_the_parents(folder):
    files.add("TCS.NS", pdf(["ICICI SECURITIES LIMITED", "The Company is a wholly-owned subsidiary of ICICI Bank Limited.", NOTE, NOTE, "The final dividend paid was 24 rupees per equity share.", "Its brokerage income came from 80 branches."]), "AR", "2026-10-01", "a.pdf")
    files.add("TCS.NS", pdf(["ICICI Bank Limited", NOTE, NOTE, "The final dividend declared was 12 rupees per equity share."]), "Bank AR", "2026-10-01", "b.pdf"); t = "ICICIBANK.NS"
    ask = lambda q: {p["title"][:16] for p in agent._file_passages(q, t, agent._subject(q, t), 5)}
    assert ask("what dividend did ICICI Bank declare") == {"ICICI Bank Limit"} and "ICICI Securities" in ask("what dividend did ICICI Securities pay") and ask("ICICI Bank brokerage branches") >= {"ICICI Securities"}


def test_the_row_with_the_name_asked_about_comes_first(folder):
    files.add("ICEMAKE.NS", pdf(PAGE + ["Total net income         11.2        13.9", "Total income             81.2        93.9"]), "Results", "2026-10-15")
    p = next(p for p in files.passages("ICEMAKE.NS") if p["kind"] == "table"); assert files._row_named(p, files.words("total income in fy26")) and not files._row_named(p, files.words("total rooms"))


def test_files_are_read_beside_the_apps_own_pages(folder, monkeypatch):
    """A question that an app page answers used to skip the user's files altogether."""
    files.add("TCS.NS", pdf(["ICICI Bank Limited", NOTE, NOTE, "The regulator imposed a penalty of 98 lakh rupees for card issuance problems, and fraud risks remain.", "Target price: Rs. 1,672 with a buy rating from SMIFS.", "Source: Company, SMIFS Research"]), "Update", "2026-10-01", "x.pdf"); t = "ICICIBANK.NS"
    for q, want in (("What problems hit ICICIBANK in the past?", "penalty"), ("What could ICICIBANK be worth in 6 months?", "1,672"), ("If I buy 100 shares of ICICIBANK and sell in 3 months, what is my profit?", "1,672")):
        r = agent.ask(None, q, t, today="2026-12-28"); d = r["details"]; mine = [s for s in r["sources"] if s["type"] == "your file"]
        assert d["files_searched"] == 1 and d["app_pages_used"] and any(want in s["chunk"]["text"] for s in mine) and mine[0]["publisher"] == "Your file, written by SMIFS", q
    assert agent.ask(None, "What could ICICIBANK be worth in 6 months?", t, today="2026-12-28", use_files=False)["details"]["files_searched"] == 0


def test_the_uploaded_report_is_found_from_any_stock(folder, monkeypatch):
    files.add("TCS.NS", pdf(["ICICI Bank Limited", NOTE, NOTE, "The order book reached 777 crore rupees."]), "Update", "2026-10-01", "x.pdf")
    for q in ("what does the uploaded file say about the order book", "summarise the report I added"):
        d = agent.ask(None, q, "INFY.NS", today="2026-12-28")["details"]; assert [c["symbol"] for c in d["companies"]] == ["ICICIBANK"] and d["files_searched"] == 1, q


def test_a_title_names_the_unlisted_company():
    f = files._titled; assert f("ICICI anual reports", "ICICI Securities Limited", False) == "ICICI Securities Limited: ICICI anual reports" and f("ICICI_Securities AR", "ICICI Securities Limited", False) == "ICICI_Securities AR" and f("icici reports", "ICICI Bank Limited") == "icici reports"


def test_suggestions_start_with_what_the_files_answer():
    from core import suggest as G
    a = G.after("What problems hit ICICIBANK in the past?", "ICICIBANK", [], ["My files", "App pages"], True); assert any("report" in x or "risks" in x for x in a[:2]) and len(a) == len(set(a)) == 4


def test_a_symbol_in_a_file_name_does_not_hide_the_other_reports(folder):
    """Every question that said "ICICIBANK" was answered from the one file with that in its name."""
    files.add("TCS.NS", pdf(["ICICI Bank Limited", NOTE, NOTE, "Analysts and their targets are shown in a chart."]), "StockReportsPlus_ICICIBANK-IN", "2026-10-02", "a.pdf")
    files.add("TCS.NS", pdf(["ICICI Bank Limited", NOTE, NOTE, "Target price: Rs. 1,672 with a buy rating."]), "Q1 update", "2026-10-01", "b.pdf"); t = "ICICIBANK.NS"; q = "What are analysts' targets for ICICIBANK?"
    assert files._cited(q, t)[0] is None and "1,672" in agent._file_passages(q, t, agent._subject(q, t), 5)[0]["text"]
