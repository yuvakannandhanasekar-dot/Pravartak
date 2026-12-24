"""Company accounts, comparisons and reports added by the user."""
import json
import pandas as pd
import pytest
from core import assistant as A, company as C, data, files

NOW = pd.Timestamp("2026-12-24")
pytestmark = pytest.mark.skipif(not C.has("INFY.NS"), reason="company data has not been downloaded")


def pdf(lines):
    """A one-page PDF with the given lines."""
    body = "BT /F1 10 Tf 40 780 Td " + " ".join(f"({l}) Tj 0 -14 Td" for l in lines) + " ET"
    obj = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>", "<</Type/Page/Parent 2 0 R/MediaBox[0 0 700 800]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>", f"<</Length {len(body)}>>\nstream\n{body}\nendstream", "<</Type/Font/Subtype/Type1/BaseFont/Courier>>"]
    out, at = "%PDF-1.4\n", []
    for i, o in enumerate(obj, 1): at.append(len(out)); out += f"{i} 0 obj\n{o}\nendobj\n"
    x = len(out); out += f"xref\n0 {len(obj) + 1}\n0000000000 65535 f \n" + "".join(f"{a:010d} 00000 n \n" for a in at) + f"trailer\n<</Size {len(obj) + 1}/Root 1 0 R>>\nstartxref\n{x}\n%%EOF"
    return out.encode()


PAGE = ["Ice Make Refrigeration Limited told investors that its order book reached 412 crore rupees in September,", "and that the new factory in Gujarat will begin making freezers before the end of the financial year.", "The company also said that demand from dairies and ice cream makers remained strong during the quarter.", "It expects to hire more engineers for the new factory and to open service centres in several states.", "",
        "Rupees crore         Q1 FY27     Q2 FY27", "Cold rooms            51.2        63.9", "Freezers              22.4        25.1"]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "_dir", lambda t: tmp_path / t); files.passages.cache_clear(); files._index.cache_clear()
    yield
    files.passages.cache_clear(); files._index.cache_clear()


def test_nothing_announced_after_the_cutoff():
    a = pd.read_parquet(data.DATA / "accounts.parquet"); assert a.end.max() < data.CUTOFF and (a.announced.dropna() <= data.CUTOFF).all()
    assert "September 2026" not in "".join(C.quarterly("SBIN.NS"))      # announced on 3 November
    q = a[(a.end == "2026-09-30")]; assert q.announced.notna().all()


def test_known_figures():
    """Figures the companies themselves published."""
    assert "₹49,210 crore" in C.yearly("TCS.NS")[0] and "₹80,775 crore" in C.yearly("RELIANCE.NS")[0]
    assert "US$20,158 million" in C.yearly("INFY.NS")[0]
    t = C.table(); assert 14000 < t.profit["HCLTECH.NS"] < 20000 and 25000 < t.profit["INFY.NS"] < 32000      # one mislabelled in dollars, one truly in dollars


@pytest.mark.parametrize("t,cap", [("LICI.NS", 480000), ("BOSCHLTD.NS", 110000), ("RELIANCE.NS", 1576000)])
def test_market_value(t, cap):
    assert .7 < C.table().market_cap[t] / cap < 1.4


@pytest.mark.parametrize("q,t,want", [
    ("what is the revenue of TCS", "INFY.NS", "Tata Consultancy"), ("how much debt does Reliance have", "INFY.NS", "total debt"), ("who is the ceo of infosys", "TCS.NS", "Senior people"), ("what is the p/e ratio of tcs", "INFY.NS", "Price to earnings"),
    ("what does Titan do", "INFY.NS", "Titan"), ("who owns Wipro", "INFY.NS", "promoters"), ("what is its net profit", "SBIN.NS", "State Bank"), ("how many employees does TCS have", "INFY.NS", "employees"), ("free cash flow of ITC", "INFY.NS", "Free cash flow".lower()),
    ("which bank has the highest profit", "INFY.NS", "State Bank of India"), ("top 5 pharma companies by revenue", "INFY.NS", "Sun Pharma"), ("companies with the most debt", "INFY.NS", "Reliance"), ("which IT company has the highest net profit", "TCS.NS", "| 1 | Tata Consultancy"), ("fastest growing FMCG companies", "INFY.NS", "Revenue growth")])
def test_basic_answers(q, t, want):
    assert want in A.offline(q, NOW, t)[0]


@pytest.mark.parametrize("q,t,not_want", [("why is the error rate high", "INFY.NS", "Yahoo"), ("500 shares of TCS profit in 6 months", "INFY.NS", "Quarterly results"), ("which stock is most volatile", "INFY.NS", "companies compared"), ("infosys closing price on 12 march 2020", "INFY.NS", "Yearly results"), ("what is the net interest margin", "HDFCBANK.NS", "Yahoo")])
def test_other_questions_keep_their_answers(q, t, not_want):
    assert not_want not in A.offline(q, NOW, t)[0]


def test_several_companies():
    assert A._several("Compare the profit and debt of TCS and Infosys", "RELIANCE.NS") == ["TCS.NS", "INFY.NS"] and A._several("what is its debt", "RELIANCE.NS") == []


@pytest.mark.parametrize("q", ["what are its assets and liabilities", "what products does it sell", "tell me about the balance sheet", "which sector is it in", "is it a strong company", "what is its revenue growth", "who is the managing director", "is it overvalued", "what services does it offer", "what is the market cap", "total debt and interest", "is the company profitable"])
def test_business_words_are_not_company_names(q):
    assert A._about(q, "INFY.NS") == [] and "Infosys" in A.offline(q, NOW, "INFY.NS")[0]


@pytest.mark.parametrize("q,t", [("profit of tata consumer products", "TATACONSUM.NS"), ("hdfc asset management profit", "HDFCAMC.NS"), ("revenue of yes bank", "YESBANK.NS"), ("debt of bajaj finance", "BAJFINANCE.NS"), ("bank of baroda net profit", "BANKBARODA.NS"), ("balrampur chini sales", "BALRAMCHIN.NS"), ("dividend yield of coal india", "COALINDIA.NS"), ("sun pharma earnings", "SUNPHARMA.NS"), ("who runs asian paints", "ASIANPAINT.NS"), ("ultratech cement debt", "ULTRACEMCO.NS"), ("adani ports cash flow", "ADANIPORTS.NS"), ("p/e of hindustan unilever", "HINDUNILVR.NS"), ("general insurance corporation profit", "GICRE.NS"), ("life insurance corporation revenue", "LICI.NS"), ("power grid debt", "POWERGRID.NS"), ("larsen and toubro revenue", "LT.NS"), ("mahindra and mahindra profit", "M&M.NS")])
def test_the_right_company_is_found(q, t):
    assert A._about(q, "INFY.NS")[0] == t and A._several(q, "INFY.NS")[0] == t


def test_side_by_side_is_in_order():
    x = next(i for i in C.side_by_side(["ICICIBANK.NS", "HDFCBANK.NS"]) if i.startswith("net margin")); assert x.index("HDFC") < x.index("ICICI") and "28.2%" in x
    assert "Side by side" in A.offline("compare the profit of TCS and Infosys", NOW, "ITC.NS")[0]


def test_its_means_the_selected_stock():
    assert A._several("How has its profit changed, and how does it compare with Infosys?", "TCS.NS") == ["TCS.NS", "INFY.NS"] and A._several("is it cheaper than Wipro", "HDFCBANK.NS") == ["HDFCBANK.NS", "WIPRO.NS"]
    assert A._several("what does Infosys do and is it profitable", "TCS.NS") == ["INFY.NS"]
    a = A.offline("how does its profit compare with Infosys", NOW, "TCS.NS")[0]; assert "Tata Consultancy" in a and "Infosys" in a


def test_missing_facts_are_admitted():
    assert "does not give bad loans" in C.lookup("SBIN.NS", "gross npa")["note"]


def test_every_company_can_be_asked_about():
    """No company's figures may break the answer."""
    for t in C.profiles().index[::7]:
        json.dumps(C.lookup(t, "fundamentals, business, ceo and owners"), ensure_ascii=False); C.answer(t, "revenue, debt and valuation"); C.frame(t, "Q"); C.frame(t, "Y")


def test_added_report_is_searched(folder):
    r = files.add("ICEMAKE.NS", pdf(PAGE), "Investor call", "2026-10-15"); assert r["names_company"] and r["pages"] == 1
    p = C.lookup("ICEMAKE.NS", "what is the order book")["passages_from_reports_the_user_added"]; assert "412 crore" in p[0]["text"] and "Investor call, 15 October 2026, page 1" == p[0]["source"]
    assert "Q1 FY27 51.2; Q2 FY27 63.9" in " ".join(x["text"] for x in files.passages("ICEMAKE.NS"))
    assert "412 crore" in A.offline("what is the order book of Ice Make", NOW, "INFY.NS")[0] and not files.search("order book", ticker="INFY.NS")
    with pytest.raises(ValueError, match="already"): files.add("ICEMAKE.NS", pdf(PAGE), "investor call", "2026-10-15")
    files.remove("ICEMAKE.NS", r["id"]); assert not files.search("order book", ticker="ICEMAKE.NS") and not files.documents("ICEMAKE.NS")


def test_bad_reports_are_refused(folder):
    with pytest.raises(ValueError, match="30 October"): files.add("TCS.NS", pdf(PAGE), "Late", "2026-11-05")
    with pytest.raises(ValueError, match="not a PDF"): files.add("TCS.NS", b"hello", "x", "2026-10-01")
    with pytest.raises(ValueError, match="scan"): files.add("TCS.NS", pdf(["1 2 3"]), "x", "2026-10-01")
    with pytest.raises(ValueError, match="could not be read|scan"): files.add("TCS.NS", b"%PDF-1.4 broken", "x", "2026-10-01")
    assert not files.add("TCS.NS", pdf(PAGE), "Wrong company", "2026-10-01")["names_company"]


def test_reports_can_be_added_to_hdfc_bank_too(folder):
    n = len(files.passages("HDFCBANK.NS")); files.add("HDFCBANK.NS", pdf(PAGE), "Extra", "2026-10-15"); assert len(files.passages("HDFCBANK.NS")) > n


def test_forecasts_do_not_use_the_accounts():
    import inspect
    from core import models, service
    assert "company" not in inspect.getsource(service).split("def ")[0] and "company." not in inspect.getsource(models)


@pytest.mark.parametrize("q,ranked", [("what is the net profit of HDFC Bank in Q2 FY27", False), ("what is the revenue of Yes Bank", False), ("what was hdfc bank's net profit in fy26", False), ("what is the debt of Axis Bank", False), ("what is the profit of Bank of Baroda", False),
                                      ("which bank has the highest profit", True), ("top 5 banks by profit", True), ("what is the most profitable bank", True), ("where does HDFC Bank rank among banks by profit", True)])
def test_a_bank_name_is_not_a_request_to_rank_banks(q, ranked): assert bool(C.rank_question(q)) == ranked
