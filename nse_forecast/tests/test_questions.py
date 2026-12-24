"""Questions worded as a person would ask them, and the topic (or kind of stock answer) each should reach."""
import re
import pandas as pd, pytest
from core import assistant as A, data, knowledge as K, record

MODEL = [("how does your model work?", "How the models work"), ("what algorithm do you use", "How the models work"), ("explain geometric brownian motion", "GBM"), ("what is heston", "Heston"),
 ("What does Merton do differently", "Merton jump diffusion"), ("what is arima order 0 1 0", "ARIMA"), ("why do all the models give almost the same price", "Differences between the models"),
 ("how do you combine the five models", "Average of all"), ("what is drift", "Drift (assumed growth)"), ("why does the prediction always go up", "Drift (assumed growth)"), ("what does volatility mean", "Volatility"),
 ("what does the shaded area mean", "The 80% range"), ("why is the range so big and wide", "The 80% range"), ("why is the predicted line so flat", "The predicted price"), ("what does chance of a higher price mean", "Chance figures"),
 ("how many years of history are the models trained on", "How the models are fitted"), ("how many simulations do you run", "Simulation"), ("why did the prediction change since yesterday", "Why predictions change"),
 ("how accurate is the model", "Accuracy"), ("what is the error rate", "Accuracy"), ("are annual reports used in the forecast", "Annual reports and forecasts"), ("was a more cautious middle price tested", "Cautious prices and resized ranges"), ("what is the forecast diary", "The forecast diary"), ("how does the diary work", "The forecast diary"), ("are my forecasts saved", "The forecast diary"), ("do resized ranges help", "Cautious prices and resized ranges"), ("do annual reports improve the prediction", "Annual reports and forecasts"), ("which model is the most accurate", "Which model is best"), ("which model should I use", "Which model is best"),
 ("how did you test the model", "How the models were tested"), ("is the model overfitted", "How the models were tested"), ("why is there a huge gap between predicted and actual price", "Predicted against actual"),
 ("how can we reduce the error", "Reducing the error"), ("how to improve the accuracy of the model", "Reducing the error"), ("where do you get your data from", "The data"),
 ("why does the model only use data until october", "The 30 October cut-off"), ("does the model learn automatically", "Updating the models"), ("how many companies do you cover", "Stocks covered"),
 ("are dividends included", "Dividends and splits"), ("how far into the future can the model predict", "How far ahead"), ("can you predict intraday prices", "How far ahead"), ("what does event strength do", "Adding an event"),
 ("how is the event drift percentage calculated", "Event percentages"), ("how are shocks detected", "Sudden moves"), ("does the news change the prediction", "News and predictions"), ("does the model look at company earnings", "News and predictions"),
 ("how is net profit calculated", "Profit calculation"), ("are taxes included", "Profit calculation"), ("why is the best day to sell always the last day", "Best days"), ("what are the limitations of the model", "Assumptions and limits"),
 ("is this machine learning", "Machine learning"), ("why didn't you use LSTM", "Machine learning"), ("can the model predict a market crash", "Crashes"), ("can I trust these predictions", "How far to trust it"),
 ("is this guaranteed", "How far to trust it"), ("how do I use this app", "Using the app"), ("is my pdf used by the model", "The 2026 trend report"), ("who are you", "This assistant"), ("can it forecast my whole portfolio", "Several stocks together"),
 ("what is GBM good for", "GBM"), ("what model does the assistant use to respond", "This assistant"), ("are you using qwen", "This assistant"), ("what is garch", "GARCH"), ("explain volatility clustering", "GARCH"), ("what does regime switching do", "Regime switching"), ("do you use a hidden markov model", "Regime switching"),
 ("how does the lightgbm model work", "Machine-learning hybrid"), ("did adding garch and the hybrid improve the results", "What the newer models added"), ("is heston better than merton", "Which model is best"), ("explain the model in simple words", "How the models work"), ("what is the time period of training data", "How the models are fitted"),
 ("why did HDFC Bank go above the predicted range", "Predicted against actual"), ("does my chat train the model", "Updating the models"), ("why are ipo stocks missing", "Stocks covered"), ("can it predict nifty 50", "Stocks covered"),
 ("why is my stock not in the list", "Stocks covered"), ("who made you", "This assistant"), ("does it consider inflation and interest rates", "News and predictions"), ("how do you calculate risk", "Volatility"),
 ("why do you use only closing prices", "The data")]
NOW = pd.Timestamp("2026-12-23")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(A, "_start", lambda t: {})


@pytest.mark.parametrize("last", [None, "INFY.NS"])
@pytest.mark.parametrize("q,topic", MODEL)
def test_model_question(q, topic, last):
    fn = {x[0]: x[1] for x in K.TOPICS}[topic]
    a, _ = A.offline(q, NOW, last)
    assert a.startswith(fn(last)[:60]), a[:150]


def test_every_topic_answers():
    for title, fn, _ in K.TOPICS:
        for t in (None, "INFY.NS", "KISSHT.NS"):
            assert len(fn(t)) > 60 and not re.search(r"\bnan\b", fn(t)), title


@pytest.mark.parametrize("q,want", [("what is the volatility of TCS", "Tata Consultancy"), ("what parameters does the model use for reliance", "Model settings for Reliance"), ("why does the model predict that price for hdfc bank", "HDFC Bank"),
 ("compare GBM and Heston", "Heston"), ("why did yes bank fall in 2020", "moratorium"), ("price of infosys in 6 months", "Predicted close"), ("buy 100 shares of tcs and sell in 3 months", "Chance of any profit"),
 ("what will TCS be worth on 30 june 2027", "2027-06-30"), ("trend for infosys in 2026", "-27.3%"), ("INFY", "Predicted close"), ("tell me about tata steel", "**Tata Steel"), ("how sure are you about this", "Trust the ranges"), ("why are there two years max", "two years"),
 ("should I buy reliance", "Reliance Industries"), ("is this investment advice", "not a licensed adviser"), ("which stock is most volatile", "Most volatile stocks"), ("which stock will go up the most", "Highest modelled chance"),
 ("sbi forecast for 3 months", "State Bank of India Limited on".replace(" Limited", "")), ("what is the drift for infosys", "Infosys"), ("thanks", "welcome")])
def test_stock_question(q, want):
    assert want in A.offline(q, NOW)[0]


@pytest.mark.parametrize("q", ["who won the world cup", "write me a poem", "what is the capital of France"])
def test_unknown_question_is_admitted(q):
    assert "don't have an answer" in A.offline(q, NOW, "INFY.NS")[0]


@pytest.mark.parametrize("q,want", [
    ("score sheet of reliance on 12 march 2026", "Thursday, 12 March 2026"), ("score sheet of reliance on 2026-03-12", "1,392.20"), ("reliance score card on 12/03/2026", "1,392.20"), ("reliance on March 12, 2026", "1,392.20"),
    ("what was the closing price of reliance on the 12th of march 2026", "1,392.20"), ("reliance score sheet on 30th october 2026", "30 October 2026"), ("score sheet of reliance", "30 October 2026"),
    ("yes bank on 6 march 2020", "Yes Bank moratorium"), ("why did yes bank fall on 6 march 2020", "Yes Bank moratorium"), ("infosys record on 15 march 2026", "last trading day before it"),
    ("infosys price in march 2020", "Lowest price"), ("infosys from 1 january 2020 to 31 march 2020", "31 March 2020"), ("infosys on 5 may 1980", "no prices that early"), ("maruti on 31 march 2025", "Maruti Suzuki")])
def test_past_date_gives_the_record(q, want):
    a, _ = A.offline(q, NOW, "HDFCBANK.NS")
    assert want in a and "trend report" not in a, a[:300]


@pytest.mark.parametrize("q,want", [("show me the score sheet on 12 march 2020", "HDFC Bank"), ("score card on 5 may 2015", "HDFC Bank"), ("score sheet of sbi card on 5 may 2022", "SBI Cards"),
                                    ("sbi life on 5 may 2022", "SBI Life"), ("sbi on 5 may 2022", "State Bank of India"), ("score sheet of zomato on 5 may 2022", "ETERNAL"), ("score sheet of qwertycorp on 5 may 2022", "don't recognise")])
def test_score_sheet_is_not_mistaken_for_a_company(q, want):
    assert want in A.offline(q, NOW, "HDFCBANK.NS")[0]


def test_record_follows_the_last_stock_and_matches_the_data():
    a, t = A.offline("what was its volume on 12 march 2026", NOW, "RELIANCE.NS"); assert "2.09 crore" in a and t == "RELIANCE.NS"
    r = A.daily_record("RELIANCE", "2026-03-12"); assert (r["open"], r["close_rupees"], r["date"]) == (1390.0, 1392.2, "2026-03-12") and r["change_pct"] == pytest.approx(.14, abs=.01)


@pytest.mark.parametrize("q,want", [("maruti price in 6 months", "2027-06-23"), ("infosys on 31 march 2027", "2027-03-31"), ("price of infosys by june", "2027-06-30"), ("trend for reliance in 2026", "trend report"), ("why does the model only use data until october 2026", "because that is the dataset")])
def test_future_and_other_questions_still_work(q, want):
    assert want in A.offline(q, NOW)[0]


@pytest.mark.parametrize("q,want", [
    ("full history of infosys", "full history to 30 October 2026"), ("when was zomato listed", "Listed on the NSE | 23 Jul 2021"), ("show history", "HDFC Bank Limited: full history"),
    ("daily prices of infosys in march 2020", "(21 trading days)"), ("infosys daily prices until october 30 2026", "30\u00a0Oct\u00a02026"), ("last 5 days of tcs", "(5 trading days)"), ("infosys in 2020", "+71.76%"),
    ("daily data of reliance from 1 oct 2026 to 30 oct 2026", "(20 trading days)"), ("full history of JPL", "Jio Platforms Limited: full history"), ("forecast for JPL in 6 months", "too little price history"),
    ("history of problems at infosys", "Past problems"), ("reliance on 15 january 2026", "14 January 2026"), ("how much history does the model use", "Yahoo Finance"), ("daily prices", "HDFC Bank Limited: daily prices")])
def test_history_questions(q, want):
    a, _ = A.offline(q, NOW, "HDFCBANK.NS"); assert want in a, a[:300]


def test_every_company_has_a_record_on_30_october_2026():
    d = pd.read_parquet(data.DATA / "prices.parquet", columns=["Ticker", "Date"], filters=[("Date", "==", data.CUTOFF)])
    assert set(d.Ticker) == set(data.companies().index)
    for t in data.companies().index[::260]:      # a spread of companies, old and new, through every kind of answer
        x = record.daily(t); assert x.index[-1] == data.CUTOFF and x.index.is_unique and (x.Close > 0).all()
        assert record.full_text(record.full(t), t) and record.csv(t).count(b"\n") == len(x) + 1
        A.company_history(t); assert A.daily_prices(t, "2026-10-01", "2026-12-31")["rows"][-1].startswith("2026-10-30")


def test_a_rise_is_never_called_a_fall():
    a, _ = A.offline("full history of JPL", NOW); assert "one-day rise" in a and "one-day fall" not in a


@pytest.mark.parametrize("q", ["what was the average 91-Day Treasury Bill before october 30th for 2026", "91-Day Treasury Bill", "give 91tb price of today", "gold bond price on 5 may 2022"])
def test_other_investments_are_not_taken_for_companies(q):
    assert "covers NSE-listed company shares only" in A.offline(q, NOW, "HDFCBANK.NS")[0]
