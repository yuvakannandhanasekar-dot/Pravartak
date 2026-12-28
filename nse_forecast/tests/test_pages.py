"""Opens every page the way a user would. Needs internet for live prices, but falls back without it."""
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def no_local_model(monkeypatch):
    """These tests check the app itself, so they must not depend on a Qwen model being installed."""
    import streamlit as st
    from core import qwen
    monkeypatch.setattr(qwen, "BASE", "http://127.0.0.1:9"); st.cache_data.clear()


def open_page(p):
    a = AppTest.from_file(APP, default_timeout=60).run()
    return a.switch_page(f"app_pages/{p}.py").run()


@pytest.mark.parametrize("p", ["forecast", "planner", "events", "company", "screener", "accuracy", "diary", "assistant"])
def test_page_opens(p):
    a = open_page(p)
    assert not a.exception, [e.message for e in a.exception]
    assert not a.error
    print(p, [(m.label, m.value, m.delta) for m in a.metric], [w.value[:80] for w in a.warning])


def test_chat_replies():
    a = open_page("assistant"); a.segmented_control(key="engine").set_value("App data").run()
    a.chat_input[0].set_value("What problems hit Infosys in 2019?").run()
    assert not a.exception
    assert "whistleblower" in a.chat_message[1].markdown[-1].value.lower()


def test_chat_gives_the_record_for_a_past_day():
    a = open_page("assistant"); a.segmented_control(key="engine").set_value("App data").run()
    a.chat_input[0].set_value("score sheet of reliance on 12 march 2026").run()
    assert not a.exception
    v = " ".join(m.value for m in a.chat_message[1].markdown)
    assert "1,392.20" in v and "trend report" not in v


def test_chat_offers_the_daily_history_as_a_download():
    a = open_page("assistant"); a.segmented_control(key="engine").set_value("App data").run()
    a.chat_input[0].set_value("full history of infosys").run()
    assert not a.exception and "Year-end close" in a.chat_message[1].markdown[-1].value
    assert any("INFY" in b.label for b in a.get("download_button"))


def test_profit_graph_ends_at_the_headline_figures_and_switches():
    import numpy as np
    from core import planner as P
    X = np.exp(np.cumsum(np.random.default_rng(1).normal(0, .02, (3000, 60)), axis=1)) * 100; X[:, 0] = 100; c = P.Costs()
    for i, bp in ((0, 100.0), (10, None), (0, 80.0)):
        g, e = P.projection(X, i, 59, 50, c, bp), P.evaluate(X, i, 59, 50, c, bp)
        assert len(g) == 60 - i and np.allclose(g.iloc[-1][["low", "mid", "high"]].astype(float), [e["p10"], e["median"], e["p90"]])
        assert (g.low <= g.q25).all() and (g.q25 <= g.mid).all() and (g.mid <= g.q75).all() and (g.q75 <= g.high).all()
    assert P.projection(X, 0, 59, 50, c, 100.0).high.iloc[0] < 0      # sold at once, only the charges are lost
    a = open_page("planner")
    for k, v in (("p_unit", "%"), ("p_view", "Each model"), ("p_unit", "₹")):
        a.segmented_control(key=k).set_value(v).run(); assert not a.exception, [x.message for x in a.exception]
    a.pills(key="p_models").set_value([]).run(); assert not a.exception
