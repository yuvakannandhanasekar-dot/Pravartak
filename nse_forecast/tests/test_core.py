import numpy as np, pandas as pd, pytest
from core import data, events as E, planner as P, service as S, assistant as A
from core.calendar import future_days
from core.live import classify
from core.models import MODELS, Params, clean_close, simulate

FLAT = Params(100, 0.08, 0.08, 1, 0.3, 4, -0.02, 0.05, 0.27, 0.09, 5, 0.09, 0.5, -0.5, {"order": (0, 1, 0), "ar": [], "ma": [], "sd": 0.3 / 252**.5, "tail": [], "etail": []}, 700,
              garch={"alpha": .05, "gamma": .05, "beta": .88, "nu": 6, "long": .09 / 252, "now": .09 / 252, "z": np.random.default_rng(0).standard_normal(5000).astype("float32")},
              regime={"tilt": np.array([-.0004, .0004, 0]), "sd": np.array([.3, .3, .3]) / 252**.5, "P": np.array([[.98, .01, .01]] * 3), "now": np.array([.98, .01, .01]), "share": np.array([.98, .01, .01])},
              hybrid={"days": np.array([5, 21, 63, 126, 252]), "q": np.array([-1.2816 * .3 * np.sqrt(np.array([5, 21, 63, 126, 252]) / 252) + .08 * np.array([5, 21, 63, 126, 252]) / 252,
                      .08 * np.array([5, 21, 63, 126, 252]) / 252, 1.2816 * .3 * np.sqrt(np.array([5, 21, 63, 126, 252]) / 252) + .08 * np.array([5, 21, 63, 126, 252]) / 252])})


@pytest.mark.parametrize("m", MODELS)
def test_model_growth_and_spread(m):
    x = simulate(m, FLAT, 252, 20000)
    assert x.shape == (20000, 253) and (x > 0).all() and (x[:, 0] == 100).all()
    want = 100 * np.exp(0.08 + 0.045) if m == "ABM" else 100 * np.exp(0.08)
    assert np.median(x[:, -1]) == pytest.approx(want * (np.exp(-.0004 * 252) if m == "Regime" else 1), rel=0.03)
    assert 0.24 < np.log(x[:, 21] / 100).std() * 12**.5 < 0.36


def test_garch_recovers_known_settings():
    from core import advanced as V
    rng = np.random.default_rng(1); h, x = 4e-4, np.empty(5000)
    for t in range(5000):
        x[t] = h**.5 * rng.standard_t(6) * (4 / 6)**.5
        h = 4e-4 * .03 + (.05 + .08 * (x[t] < 0)) * x[t]**2 + .88 * h
    g = V.fit_garch(x)
    assert g["beta"] == pytest.approx(.88, abs=.04) and g["alpha"] + g["gamma"] / 2 == pytest.approx(.09, abs=.03)


def test_regimes_recover_known_states_and_do_not_look_ahead():
    from core import advanced as V
    rng = np.random.default_rng(1); P = np.array([[.98, .01, .01], [.01, .98, .01], [.03, .03, .94]]); s, x = 0, np.empty(6000)
    for t in range(6000):
        s = rng.choice(3, p=P[s]); x[t] = [-.002, .002, 0][s] + [.012, .008, .03][s] * rng.standard_normal()
    r = V.fit_regimes(x); assert np.allclose(r["sd"][0], [.012, .008, .03], rtol=.1)
    a, _, _ = V.filter_regimes(x[None], r["mu"], r["sd"], r["P"], np.full((1, 3), 1 / 3)); b, _, _ = V.filter_regimes(x[None, :3000], r["mu"], r["sd"], r["P"], np.full((1, 3), 1 / 3))
    assert np.allclose(a[0, 2999], b[0, -1])


def test_hybrid_features_and_targets_do_not_look_ahead():
    from core import ml
    rng = np.random.default_rng(0); d = data.macro()["Nifty 50"].dropna().loc["2018":"2021"].index
    R = pd.DataFrame(rng.standard_normal((len(d), 5)) * .02, d, ["INFY.NS", "TCS.NS", "SBIN.NS", "ITC.NS", "LT.NS"]).astype("float32"); turn = R * 0 + 1
    at = d[[600]]; full = ml.features(R, turn, at, d[600]); cut = ml.features(R.iloc[:601], turn.iloc[:601], at, d[600])
    pd.testing.assert_frame_equal(full, cut)
    assert ml.target(R, full, 5)[0] * full.gv[0] * (5 / 252)**.5 == pytest.approx(float(R.iloc[601:606, 0].sum()), rel=1e-3)
    assert np.isnan(ml.target(R.iloc[:601], cut, 5)).all()


def test_blend_gives_hybrid_half_the_weight():
    from core.models import blend, STAT
    x = {k: np.full((400, 2), 100.) for k in STAT} | {"Hybrid": np.full((400, 2), 110.)}
    b = blend(x, 7000)
    assert len(b) == 7000 and (b[:, 1] > 105).sum() == 3500


def test_event_drift_moves_price_by_measured_amount():
    imp = {"d1": -5.0, "d5": -10.0, "d21": -8.0}
    e = E.drift_path(imp, 60)
    for d, k in ((1, "d1"), (5, "d5"), (21, "d21")):
        assert 100 * np.expm1(e[:d].sum()) == pytest.approx(imp[k])
    a, b = simulate("GBM", FLAT, 60, 4000), simulate("GBM", FLAT, 60, 4000, extra=e)
    assert np.median(b[:, 21]) / np.median(a[:, 21]) == pytest.approx(0.92, abs=1e-3)


def test_price_glitch_removed_but_real_crash_kept():
    d = pd.bdate_range("2020-01-01", periods=6)
    assert len(clean_close(pd.Series([10, 10.1, 101, 10.2, 10.1, 10], d))) == 5
    assert len(clean_close(pd.Series([10, 10.1, 5, 5.1, 5, 4.9], d))) == 6


def test_profit_by_hand():
    c = P.Costs(brokerage_pct=0, stt_pct=0.1, stamp_pct=0.015, exchange_pct=0, gst_pct=18, dp_rs=15)
    # buy 10 at 100 = 1000 + 1.15; sell 10 at 120 = 1200 - 1.2 - 15
    assert P.net_profit(100, 120, 10, c) == pytest.approx(1200 - 1.2 - 15 - 1000 - 1.15)


def test_best_days():
    up = np.tile(np.linspace(100, 130, 60), (50, 1)); vee = np.tile(np.r_[np.linspace(100, 80, 30), np.linspace(80, 120, 31)], (50, 1))
    assert P.best_sell(up, 0, 10, P.Costs())["at_end"] and P.best_buy(up, 0, 59)["i"] == 0
    assert abs(P.best_buy(vee, 0, 60)["i"] - 29) <= 1


def test_calendar_skips_weekends_and_holidays():
    d = future_days("2026-12-23", "2026-12-28")
    assert [str(x.date()) for x in d] == ["2026-12-24", "2026-12-28"]


def test_no_data_after_cutoff_in_training():
    assert data.history("RELIANCE.NS").index.max() == data.CUTOFF and data.macro().index.max() <= data.CUTOFF


def test_event_directions_match_prices():
    e = E.impacts(); m = e[e.scope == "market"].groupby("id")
    for i, g in m:
        assert np.sign(g.d1.median()) == (1 if g.direction.iloc[0] == "up" else -1), i


@pytest.mark.parametrize("q,t", [("why did yes bank fall", "YESBANK.NS"), ("INFY price", "INFY.NS"), ("hdfc bank", "HDFCBANK.NS"), ("reliance industries", "RELIANCE.NS"), ("tcs forecast", None)])
def test_find(q, t):
    r = S.find(q)
    assert (r and r[0] == t) if t else True


def test_classify():
    assert classify("SEBI issues show-cause notice to firm")[0] == "Regulatory action"
    assert classify("Company Q2 profit falls 20%")[0] == "Results shock"
    assert classify("Shares rise on strong demand") == (None, None)


def test_offline_answers(monkeypatch):
    monkeypatch.setattr(A, "_start", lambda t: {})
    now = pd.Timestamp("2026-12-23")
    assert A._date("on 21.12.2027", now) == pd.Timestamp("2027-12-21") and A._date("in 6 months", now) == pd.Timestamp("2027-06-23")
    assert "Moratorium" in A.offline("why did yes bank fall in 2020", now)[0].title()
    a, t = A.offline("buy 100 shares of infosys sell in 6 months", now); assert "Chance of any profit" in a
    assert "Predicted close" in A.offline("price on 21.12.2027", now, t)[0]


def test_2026_trend():
    y = E.trend_2026("INFY.NS")
    assert y["year"] == pytest.approx(-27.3, abs=.1) and y["october"] == pytest.approx(19.2, abs=.1) and y["agrees"] == "Yes"
    assert E.trend_2026("ULTRACEMCO.NS")["agrees"] == "No"
    a, t = A.offline("what was the trend for infosys in 2026", pd.Timestamp("2026-12-23")); assert "-27.3%" in a and t == "INFY.NS"


def test_the_8_in_10_average_leaves_out_the_best_and_worst_tenth():
    import numpy as np
    from core import planner as P
    sell = np.r_[np.full(5, 1.0), np.linspace(90, 130, 90), np.full(5, 9000.0)]; x = np.c_[np.full(100, 100.0), sell]; c = P.Costs(); e = P.evaluate(x, 0, 1, 10, c)
    pl = np.sort(P.net_profit(np.full(100, 100.0), sell, 10, c)); assert np.isclose(e["mean80"], pl[10:90].mean()) and e["p10"] < e["mean80"] < e["p90"] and e["mean80"] < pl.mean()
