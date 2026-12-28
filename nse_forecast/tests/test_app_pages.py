"""Questions about the six pages: which page answers, what is read from the wording, and that the figures equal the page's own."""
import re
import numpy as np, pandas as pd, pytest
from core import agent as G, data, diary, events as E, live, pages as P, planner, qwen as Q, service as S, web

T, NOW = "SUZLON.NS", pd.Timestamp("2026-12-24")
D0 = pd.Timestamp("2026-12-24")


@pytest.fixture(autouse=True)
def still(monkeypatch):
    monkeypatch.setattr(live, "since_cutoff", lambda t: pd.Series([40., 31.55], pd.to_datetime(["2026-11-30", "2026-12-24"]))); P._since.cache_clear()
    monkeypatch.setattr(live, "factor_moves", live.factor_moves_to_cutoff)
    monkeypatch.setattr(web, "about", lambda *a, **k: ([], [])); monkeypatch.setattr(web, "market", lambda *a: ([], [])); yield; P._since.cache_clear()


get = lambda q, t=T: P.find(q, P.wanted(q, [t], NOW), [t], t, NOW)


@pytest.mark.parametrize("q,want", [("what could it be worth in 6 months", "forecast"), ("price on 15 march 2027", "forecast"), ("will it reach 50 by december 2027", "forecast"), ("chance of a rise by june 2027", "forecast"),
    ("if I buy 200 shares and sell in 3 months what is my profit", "planner"), ("invest 50000 for one year", "planner"), ("best day to sell", "planner"), ("chance of a 20% profit in 6 months", "planner"), ("when should I sell", "planner"),
    ("how accurate are the models", "accuracy"), ("which model is best", "accuracy"), ("do annual results help", "accuracy"), ("how often is the real price inside the range", "accuracy"),
    ("which stocks have the highest chance of a rise", "stocks"), ("calmest IT stocks", "stocks"), ("stocks under ₹100 with lowest volatility", "stocks"), ("which industry is most volatile", "stocks"),
    ("what does my diary say", "diary"), ("show my saved forecasts", "diary"), ("what if crude rises 10%", "events"), ("how does the rupee affect it", "events"), ("what problems hit it in 2020", "events"), ("how did it do in 2026", "events"), ("how does it react to fraud news", "events"), ("how does garch work", "topic")])
def test_the_right_page_answers(q, want): assert want in P.wanted(q, [T], NOW)


@pytest.mark.parametrize("q", ["latest news on suzlon", "who is the ceo", "results of the last quarter", "what is the capital of france", "tell me a joke", "who won the world cup", "will it rain tomorrow", "which stocks hit a 52-week low", "why did it fall this week", "price of suzlon", "dividend history"])
def test_other_questions_are_left_to_the_other_sources(q): assert P.wanted(q, [T], NOW) == []


def test_company_names_are_not_economy_words():
    assert P.wanted("latest results of Oil India", ["OIL.NS"], NOW) == [] and "events" in P.wanted("how does crude affect Oil India", ["OIL.NS"], NOW)


def test_forecast_equals_the_page():
    a = S.on_day(S.run(T, pd.Timestamp("2027-06-24"), 31.55, D0, 4000), -1); x = get("what could it be worth in 6 months")[0]["text"]
    for r in a.to_dict("records"): assert P._row(r) in x
    assert "24 June 2027" in x and "starting from ₹31.55 on 24 December 2026" in x


def test_forecast_dates_limits_and_levels():
    assert "past the two-year limit" in get("forecast for 1 january 2032")[0]["text"] and "only forecasts days after 30 October 2026" in get("forecast for 5 march 2025")[0]["text"]
    x = get("what did you predict for 30 november 2026")[0]["text"]; assert "on 30 October 2026" in x and "Real close on 30 November 2026: ₹40.00" in x
    r = S.run(T, pd.Timestamp("2027-12-31"), 31.55, D0, 4000)["all"]; x = get("will it reach 50 by december 2027")[0]["text"]
    assert f"at least once by then: {100 * (r[:, 1:] >= 50).any(axis=1).mean():.0f}%" in x
    assert len([p for p in get("forecast for 3 months and 6 months") if p["title"].startswith("Forecast")]) == 2


def test_forecast_from_30_october():
    assert "starting from ₹" + f"{S.params(T).s0:,.2f} on 30 October 2026" in P.find("worth in 6 months", ["forecast"], [T], T, NOW, latest=False)[0]["text"]


def test_what_if_event_is_added():
    a = S.on_day(S.run(T, pd.Timestamp("2027-03-24"), 31.55, D0, 4000, ("War and geopolitics", "down"), .5), -1).iloc[-1]
    x = next(p["text"] for p in get("what if there is a war at 50% strength, where will the price be in 3 months") if p["title"].startswith("Forecast")); assert "what-if" in x and P._row(a) in x


def test_planner_equals_the_page():
    X = S.run(T, pd.Timestamp("2027-04-20"), 31.55, D0, 4000); i, j = S.index_of(X["dates"], "2027-01-15"), len(X["dates"]) - 1; c = planner.Costs(brokerage_pct=.5); e = planner.evaluate(X["all"], i, j, 250, c, None)
    x = get("buy 250 shares on 15 january 2027 and sell on 20 april 2027 with 0.5% brokerage")[0]["text"]
    for v in ("median", "mean80", "p10", "p90"): assert P.result(e[v]) in x
    assert f"Chance of any profit: {100 * e['p_profit']:.0f}%" in x and "Assumed" not in x


@pytest.mark.parametrize("q,want", [("buy 200 shares and sell in 3 months", dict(qty=200, buy="2026-12-24", sell="2027-03-24")), ("I bought 1,500 shares at 45.5, sell on 30 june 2027", dict(qty=1500, own=45.5, sell="2027-06-30")), ("invest ₹2 lakh for one year", dict(cash=200000, qty=None, sell="2027-12-24")),
    ("invest 50000 for 6 months", dict(cash=50000, sell="2027-06-24")), ("buy 10 shares on 15 january 2027 and hold for 6 months", dict(qty=10, buy="2027-01-15", sell="2027-07-15")), ("100 shares, chance of 20% profit by june 2027", dict(qty=100, target=20., sell="2027-06-30")),
    ("buy 100 shares and sell at 40 by june 2027", dict(level=40., own=None)), ("buy 100 shares at ₹30 and sell in 2 months with 0.3% brokerage", dict(own=30., target=None)), ("best day to buy", dict(qty=None, sell="2027-06-22")), ("buy on 5 january 2027 and sell on 5 march 2027", dict(qty=None, buy="2027-01-05", sell="2027-03-05"))])
def test_trades_are_read_from_the_words(q, want):
    x = P.trade(q, NOW, D0)
    for k, v in want.items(): assert (str(x[k].date()) if isinstance(v, str) else x[k]) == v, k


def test_profit_and_loss_are_named_and_assumptions_said():
    x = get("I bought 100 shares at 45 and sell in 3 months")[0]["text"]; assert "Typical result (the middle outcome): a net loss of ₹" in x and "already bought at ₹45.00" in x
    assert "no number of shares was given, so 100" in get("best day to sell")[1]["text"] and "models' day to sell" in get("best day to sell")[0]["text"]
    e = float(re.search(r"sell above about ₹([\d.]+)", x)[1]); assert abs(planner.net_profit(45., e, 100, planner.Costs())) < 1.5


def test_all_stocks_equals_the_page():
    s = data.table("signals"); s = s[(s.days == 63) & (s.model == "Average of all")].join(data.companies()[["Turnover_cr"]], on="Ticker"); s = s[s.Turnover_cr >= 1]
    x = P._stocks("top 5 stocks by chance of a rise", [], NOW)[0]["text"]; top = s.sort_values("p_up", ascending=False).iloc[0]
    assert f"1. {top.Ticker[:-3]} (" in x and "\n5. " in x and "\n6. " not in x and f"Number of stocks: {len(s):,}" in x
    assert f"above 55: {int((s.p_up > .55).sum()):,}" in P._stocks("how many stocks have a chance of rise above 55%", [], NOW)[0]["text"]


@pytest.mark.parametrize("q,want", [("calmest IT stocks over 1 year", dict(key="sigma", ascending=True, industry="Information Technology", days=252, filter=None)), ("most volatile bank stocks", dict(key="sigma", ascending=False, industry="Financial Services")), ("stocks under ₹100 with lowest volatility", dict(filter=("s0", "below", 100.), ascending=True)),
    ("top 7 stocks predicted to fall next month", dict(count=7, key="chg", ascending=True, days=21)), ("which stocks does the hybrid model rate highest for chance of a rise", dict(model="Hybrid", key="p_up"))])
def test_rankings_are_read_from_the_words(q, want):
    x = P.screen(q, NOW)
    for k, v in want.items(): assert x[k] == v, k


def test_accuracy_and_diary_figures():
    a, b = S.accuracy(); r = a[(a.days == 63) & (a.model == "Hybrid")].iloc[0]; x = P._accuracy("how accurate over 3 months", NOW)
    assert f"Hybrid: typical error {r['Typical error %']:.1f}%" in x[0]["text"] and "1 month ahead" not in x[0]["text"] and "annual results" in P._accuracy("do annual results help", NOW)[0]["title"]
    d = diary.entries(); before = (diary.DIR / "mine.jsonl").read_bytes() if (diary.DIR / "mine.jsonl").exists() else b""; x = get("what does my diary say about it")
    assert f"Your own saved forecasts: {int((d.set == 'mine').sum()):,}" in x[0]["text"] and any("locked forecasts for SUZLON" in p["title"] for p in x)
    get("what could it be worth in 6 months"); assert ((diary.DIR / "mine.jsonl").read_bytes() if before else b"") == before      # asking never writes to the diary


def test_events_figures():
    f = E.factor_effect("ONGC.NS", {"Brent crude": -10}).set_index("Factor").loc["Brent crude"]; x = get("what if crude falls 10%", "ONGC.NS")[0]["text"]; assert "moves -10%" in x and P.pc(f["Effect on stock %"]) in x
    assert P._factor("if the rupee falls 5%") == ("USD/INR", 5.) and P._factor("dollar rises 5%") == ("USD/INR", 5.) and P._factor("nifty drops 3 percent") == ("Nifty 50", -3.)
    i = E.expected_impact(T, "Fraud and governance", "down"); assert P.pc(i["d5"]) in get("how does it react to fraud news")[0]["text"]
    assert all("2020" in l for p in get("what problems hit it in 2020") for l in p["text"].splitlines() if l.startswith("- "))


@pytest.mark.parametrize("before,q,page,who,says", [("what could suzlon be worth in 6 months", "and in 1 year?", "forecast", ["SUZLON.NS"], "24 December 2027"), ("what could suzlon be worth in 6 months", "what about TCS?", "forecast", ["TCS.NS"], "24 June 2027"), ("if I buy 200 shares of suzlon and sell in 3 months what is my profit", "and in 6 months?", "planner", ["SUZLON.NS"], "200 shares")])
def test_follow_ups(before, q, page, who, says):
    full, w, named = G.app_pages(q, "INFY.NS", [before], NOW); assert w == [page] and named == who
    x = P.find(full, w, named, "INFY.NS", NOW)[0]["text"]; assert says in x or "23 December 2027" in x


def test_agent_answers_from_a_page_without_the_web(monkeypatch):
    sent = []; monkeypatch.setattr(web, "about", lambda *a, **k: pytest.fail("the web was read"))
    a = S.on_day(S.run(T, pd.Timestamp("2027-06-24"), 31.55, D0, 4000), -1).iloc[-1]; monkeypatch.setattr(Q, "_chat", lambda m, msgs, tools, *k: sent.append((msgs, tools)) or {"text": f"About {P.rs(a['Predicted close'])} [1].", "done": "stop"})
    r = G.ask("m", "what could it be worth in 6 months", T, today=NOW); assert r["details"]["status"] == "answered" and r["details"]["app_pages_used"] == ["Forecast"] and r["sources"][0]["type"] == "app page" and sent[0][1] == [] and "APP PAGE" in sent[0][0][1]["content"]


def test_agent_checks_figures_from_pages(monkeypatch):
    monkeypatch.setattr(Q, "_chat", lambda *k: {"text": "It will be ₹987.65 [1].", "done": "stop"}); r = G.ask("m", "what could it be worth in 6 months", T, today=NOW); assert "987" not in r["answer"] and r["details"]["status"] == "passages only"


def test_pages_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(P, "find", lambda *a, **k: pytest.fail("a page was read")); r = G.ask(None, "how accurate are the models", T, today=NOW, use_pages=False); assert not any(s["type"] == "app page" for s in r["sources"]) and r["details"]["app_pages_used"] == []


def test_hdfc_bank_starts_on_30_october():
    x = get("what could it be worth in 6 months", "HDFCBANK.NS")[0]["text"]; assert "on 30 October 2026" in x and "latest price" not in x


@pytest.mark.parametrize("t", ["TCS.NS", "RELIANCE.NS", "YESBANK.NS", "ITC.NS"])
def test_every_page_works_for_other_stocks(t):
    for q in ("worth in 3 months", "buy 10 shares sell in 3 months", "how does crude affect it", "biggest one-day falls", "how did it do in 2026", "average drift after each event", "what is its volatility forecast and why"):
        r = get(q, t); assert r and all(p["text"] and "nan" not in p["text"].lower().replace("finance", "").replace("governance", "").split() for p in r), q
