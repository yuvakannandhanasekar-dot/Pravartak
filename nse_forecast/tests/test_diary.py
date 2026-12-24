"""The diary must only accept forecasts of the future, never change one, and score in the right shares."""
import pandas as pd
import pytest
from core import data, diary as D

AT = "2026-12-24 12:00"


def prices(rows, splits={}):
    p = pd.DataFrame({"Close": rows}, dtype=float); p.index = pd.to_datetime(p.index); p["Stock Splits"] = 0.
    for d, k in splits.items(): p.loc[d, "Stock Splits"] = k
    return p


def put(target="2026-12-28", t="TCS.NS", at=AT, start="2026-12-23", s0=100, **k):
    return D.save(t, start, s0, target, 90, 101, 110, .5, at=at, **k)


@pytest.fixture
def only_mine(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "START", tmp_path / "none.parquet")


def test_past_dates_are_refused_and_the_first_version_stands(only_mine):
    assert not put("2026-12-24") and not put("2026-12-01") and put()
    assert not D.save("TCS.NS", "2026-12-23", 500, "2026-12-28", 1, 2, 3, .5, at=AT)
    d = D.entries(); assert len(d) == 1 and d.mid[0] == 101 and d.status[0] == "waiting"
    assert put(files=True) and len(D.entries()) == 2


def test_nothing_is_scored_before_the_day_has_closed(only_mine):
    put(); d = D.entries()
    assert D.due(d, "2026-12-28 15:00").empty and len(D.due(d, "2026-12-28 18:30")) == 1 and len(D.due(d, "2026-12-29 09:00")) == 1


def test_scores_once(only_mine):
    put(); get = lambda T, s: {"TCS.NS": prices({"2026-12-23": 100, "2026-12-28": 104, "2026-12-29": 200})}
    assert D.score("2026-12-29 09:00", get)["scored"] == 1
    d = D.entries(); assert d.actual[0] == 104 and d.status[0] == "scored"
    assert D.score("2027-01-29 09:00", lambda *a: pytest.fail("fetched again"))["scored"] == 0
    r = D.results(d).iloc[0]; assert r.set == "mine" and r.inside == 100 and r.error == pytest.approx(100 * 3 / 104) and r.no_change == pytest.approx(100 * 4 / 104)


def test_splits():
    p = prices({"2026-12-23": 50, "2026-12-28": 52}, {"2026-12-28": 2})
    assert D.real_price(p, 100, "2026-12-23", "2026-12-28", AT)[0] == 104      # saved before the split
    assert D.real_price(p, 50, "2026-12-23", "2026-12-28", AT)[0] == 52      # the saved price already allowed for it
    late = prices({"2026-12-23": 50, "2026-12-28": 52, "2027-01-10": 53}, {"2027-01-10": 2})
    assert D.real_price(late, 101, "2026-12-23", "2026-12-28", AT)[0] == 104      # a split after the target date also changes old closes


def test_holidays_delays_and_missing_prices():
    p = prices({"2026-12-23": 100, "2026-12-24": 101, "2026-12-29": 105})
    assert D.real_price(p, 100, "2026-12-23", "2026-12-28", "2026-12-30") == (101, pd.Timestamp("2026-12-24"))      # closed on the day
    q = p.iloc[:2]; assert D.real_price(q, 100, "2026-12-23", "2026-12-28", "2026-12-29") is None      # not published yet
    r = p.iloc[:1]; assert D.real_price(r, 100, "2026-12-23", "2026-12-28", "2027-01-10") is None and D.real_price(r, 100, "2026-12-23", "2026-12-28", "2027-03-10") == (None, None)


def test_an_outage_changes_nothing(only_mine):
    put()
    for get in (lambda T, s: {}, lambda T, s: {"TCS.NS": prices({"2026-12-23": float("nan")})}):
        with pytest.raises(ConnectionError): D.score("2027-06-01", get)
    assert D.entries().status[0] == "waiting"


def test_a_line_cut_short_does_not_lose_the_rest(only_mine):
    put(); f = D.DIR / "mine.jsonl"; f.write_text(f.read_text() + '{"ticker": "INF')
    assert len(D.entries()) == 1 and put(t="INFY.NS") and len(D.entries()) == 2


def test_the_locked_batch():
    d = pd.read_parquet(D.START)
    assert (d.target > d.made).all() and (d.start == data.CUTOFF).all() and not d.duplicated(["ticker", "target"]).any() and ((d.low < d.mid) & (d.mid < d.high)).all()
    with pytest.raises(FileExistsError): D.lock_start()


def test_the_forecast_page_saves_and_an_event_does_not():
    from tests.test_pages import open_page
    a = open_page("forecast"); assert not a.exception; n = len(D._read("mine.jsonl", D.COLS)); assert n == 1
    b = next(s for s in a.selectbox if s.label == "Add a possible event"); b.select_index(1).run()
    assert not a.exception and len(D._read("mine.jsonl", D.COLS)) == 1
    a.switch_page("app_pages/diary.py").run(); assert not a.exception and any("Forecast for" in x.value.columns for x in a.dataframe)


def test_the_diary_page_shows_scores_and_survives_an_outage(only_mine, monkeypatch):
    from tests.test_pages import open_page
    put("2026-11-20", at="2026-11-02 12:00", start="2026-11-02"); monkeypatch.setattr(D, "fetch", lambda T, s: {})
    a = open_page("diary"); assert not a.exception; a.button[0].click().run(); assert not a.exception and "could not be fetched" in a.warning[0].value
    monkeypatch.setattr(D, "fetch", lambda T, s: {"TCS.NS": prices({"2026-11-02": 100, "2026-11-20": 120})})
    a.button[0].click().run(); assert not a.exception and "Scored 1" in a.success[0].value and "Missed" in a.dataframe[1].value.Result.tolist()
