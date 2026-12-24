"""The supplied HDFC Bank documents: search, records, forecast effect, and nothing later than 30 October 2026."""
import json, re
import numpy as np, pandas as pd, pytest
from core import assistant as A, data, files as F, live, qwen as Q, record, service as S
from file_questions import DEV, HELD
from test_qwen import END, call, ollama, say      # noqa: F401 (fixture)

pytestmark = pytest.mark.skipif(not F.has(F.TICKER), reason="the documents are not in this copy")
T, NOW = F.TICKER, pd.Timestamp("2026-12-24")
HINT = "\n(Stock selected in the app: HDFC Bank Limited, HDFCBANK.NS)"
ask = lambda q: Q.ask("qwen3.5:9b", [{"role": "user", "content": q}], "2026-12-24")


@pytest.mark.parametrize("q,rx", DEV + HELD)
def test_search_finds_the_right_passage(q, rx):
    assert any(re.search(rx, p["title"] + p["text"]) for p in F.search(q))


def test_nothing_is_dated_after_the_cutoff():
    assert max(pd.Timestamp(p["date"]) for p in F.passages()) <= data.CUTOFF
    for x in (F.events(T).date, F.targets(T).date, F.quarters(T).known): assert x.max() <= data.CUTOFF


@pytest.mark.parametrize("f", [lambda: A.daily_record(T, "2026-11-20"), lambda: A.news(T), lambda: record.day(T, "2026-12-01")])
def test_later_data_is_refused(f, monkeypatch):
    def no(*a, **k): raise AssertionError("later data was fetched")
    for n in ("since_cutoff", "latest_price", "headlines", "factor_moves"): monkeypatch.setattr(live, n, no)
    with pytest.raises(ValueError, match="stops at 30 October 2026"): f()
    assert A.forecast(T, "2027-03-31")["start_date"] == "2026-10-30" and A.live_drivers(T)["latest_price"]["date"] == "2026-10-30"
    assert "₹692.80" in A.offline("what is today's price of HDFC Bank", NOW)[0] and "stops at" in A.offline("hdfc bank news", NOW)[0]


def test_records_hold_the_files_events_and_results():
    assert any("Q2 FY27 results" == e["title"] for e in record.day(T, "2026-10-19")["events"])
    r = record.full(T); assert len(r["quarters"]) == 6 and r["quarters"][-1]["net_profit_bn"] == 195 and "Quarterly results" in record.full_text(r, "x")
    assert "quarters" not in record.full("INFY.NS") and not any("supplied" in e["what"] for e in record.full("INFY.NS")["events"])
    json.dumps(A.company_history(T), default=str); assert A.problem_history(T)["events_in_supplied_files"]


def test_forecast_effect_is_small_uses_only_past_prices_and_leaves_others_alone():
    v = F.view(T); assert v["cases"] == 6 and 0 < v["weight"] < .25 and abs(v["shift"]) < .05 and v["bias"] < 0
    on, off = S.run(T, "2027-10-29", n=1000), S.run(T, "2027-10-29", n=1000, use_files=False); k = 252 if len(on["dates"]) > 252 else len(on["dates"]) - 1
    gain = np.log(np.median(on["all"][:, -1]) / np.median(off["all"][:, -1])); assert abs(gain - v["shift"] * k / 252) < .004
    assert not F.drift(T, 300)[252:].any()
    x = S.run("INFY.NS", "2027-03-31", n=500); y = S.run("INFY.NS", "2027-03-31", n=500, use_files=False); assert np.array_equal(x["all"], y["all"]) and x["files"] is None


@pytest.mark.parametrize("q,want", [("What is HDFC Bank's NIM?", "3.32%"), ("who is the CEO of HDFC Bank", "Bagchi"), ("HDFC Bank net profit in Q2 FY27", "19,509.96"), ("who is running HDFC Bank", "Bagchi"), ("how reliable were brokers' targets for HDFC Bank", "a year later"), ("what target price do analysts have for hdfc bank", "₹950"), ("why did HDFC Bank fall in October 2026", "Q2 FY27 results"),
                                    ("how does crude oil affect HDFC Bank", "to 30 October 2026"), ("tell me about HDFC Bank", "195.1"), ("which files does the app use", "Six documents"), ("hdfc bank close on 12 march 2020", "12 March 2020"), ("forecast hdfc bank in 3 months", "starting from ₹692.80")])
def test_basic_answers(q, want):
    assert want in A.offline(q, NOW)[0], A.offline(q, NOW)[0][:300]


def test_questions_about_the_business_do_not_get_a_price_table():
    for q in ("HDFC Bank profit in 2026", "HDFC Bank NIM in October 2026", "how did HDFC Bank's deposits do in 2025"): assert Q.exact(q, NOW, None) is None
    assert "₹712.00" in Q.exact("HDFC Bank close on 19 October 2026", NOW, None)[0]


def test_qwen_is_given_the_passages_and_the_cutoff(ollama):
    ollama["replies"] = [[*say("Gross NPA was 1.11% (results filing, 17 October 2026)."), END], [*say("ok"), END]]
    assert "1.11%" in ask("What is the gross NPA?" + HINT); sent = ollama["seen"][0]["messages"][-1]["content"]; assert "1.11%" in sent and "page" in sent and "stops at 30 October 2026" in sent
    ask("What is the gross NPA of Infosys?" + HINT); assert "Passages from" not in ollama["seen"][1]["messages"][-1]["content"]


def test_qwen_figures_not_in_the_files_are_rejected(ollama):
    lie = [*say("The NIM is 4.87%."), END]; ollama["replies"] = [lie, [*say("The NIM is 3.32%."), END]]
    assert ask("What is HDFC Bank's NIM?") == "The NIM is 3.32%." and "4.87" in ollama["seen"][1]["messages"][-1]["content"]
    ollama["replies"] = [lie, lie]
    with pytest.raises(Q.QwenError, match="not in the files"): ask("What is HDFC Bank's NIM?")


def test_rounded_figures_are_accepted():
    assert not Q._unfounded("About ₹195 billion, or 19,510 crore, up 4.7% in Q2 FY27", "195.1 billion 19,509.96 4.7%") and Q._unfounded("It was 52.1%", "51.2%") == ["52.1"]
