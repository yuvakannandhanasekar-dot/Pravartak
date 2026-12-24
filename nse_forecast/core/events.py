"""What past problems did to a stock: measured moves, scenario drift, and sensitivity to the economy."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import pandas as pd
from core import data

WINDOWS = {1: "d1", 5: "d5", 21: "d21", 63: "d63"}
PULL = 3  # the industry's average counts as this many of the stock's own events


@lru_cache(1)
def events() -> pd.DataFrame:
    return pd.read_csv(data.DATA / "events.csv", parse_dates=["date"])


@lru_cache(1)
def impacts() -> pd.DataFrame:
    d = data.table("event_impacts").merge(events().drop(columns="ticker"), on="id")
    d["Industry"] = d.Ticker.map(data.companies().Industry)
    return d


@lru_cache(1)
def shocks() -> pd.DataFrame:
    return data.table("shocks")


def scenarios() -> list[tuple[str, str]]:
    e = events()
    k = e.groupby(["scope", "category", "direction"]).size().reset_index()
    return [(r.category, r.direction) for r in k.itertuples()]


def label(cat: str, direction: str) -> str:
    return f"{cat} ({'good' if direction == 'up' else 'bad'} news)"


@lru_cache(512)
def expected_impact(ticker: str, category: str, direction: str) -> dict:
    """Average % move after this kind of event: the stock's own record, pulled towards its industry's."""
    d = impacts()
    d = d[(d.category == category) & (d.direction == direction)]
    own = d[d.Ticker == ticker]
    ind = data.companies().Industry.get(ticker)
    grp = d[d.Industry == ind] if ind and (d.Industry == ind).sum() >= 5 else d
    n_group = int(grp.id.nunique())
    out = {"past_cases": n_group, "category": category, "direction": direction, "own_events": len(own),
           "compared_with": f"{ind} stocks" if grp is not d else "all stocks with this kind of event"}
    for k, c in WINDOWS.items():
        g = grp[c].dropna().clip(-80, 150)
        gm = float(g.median()) if len(g) else 0.0
        o = own[c].dropna()
        out[c] = float((o.sum() + PULL * gm) / (len(o) + PULL))
        q = np.percentile(g, [10, 90]) if len(g) else (0, 0)
        out[c + "_lo"], out[c + "_hi"] = float(q[0]), float(q[1])
    return out


def drift_path(imp: dict, days: int, strength: float = 1.0, start: int = 0) -> np.ndarray:
    """Turn a measured 1/5/21-day move into extra log drift per day, beginning at day index `start`."""
    lv = [np.log1p(max(imp[c], -95) / 100) * strength for c in ("d1", "d5", "d21")]
    x = np.zeros(days + 21)
    x[0] = lv[0]; x[1:5] = (lv[1] - lv[0]) / 4; x[5:21] = (lv[2] - lv[1]) / 16
    return np.r_[np.zeros(start), x][:days]


def trend_2026(ticker: str) -> dict | None:
    """What the stock did from 1 January to 30 October 2026, with the trend report's reason if it covers the stock."""
    T = data.table("trends_2026"); T = T[T.Ticker == ticker]
    if T.empty:
        return None
    out = T.iloc[0].to_dict()
    ind = data.companies().Industry
    out["industry"] = ind.get(ticker) if isinstance(ind.get(ticker), str) else None
    if out["industry"]:
        p = data.table("trends_2026"); out["industry_year"] = float(p[p.Ticker.map(ind) == out["industry"]].year.median())
    R = data.table("report_check"); R = R[R.Ticker == ticker]
    out["reason"], out["agrees"] = (R.reason.iloc[0], R.agrees.iloc[0]) if len(R) else (None, None)
    return out


@lru_cache(1)
def betas() -> pd.DataFrame:
    return data.table("betas").set_index("Ticker")


FACTORS = ["Nifty 50", "Brent crude", "USD/INR", "Gold", "US 10-year yield"]


def factor_effect(ticker: str, moves: dict) -> pd.DataFrame | None:
    """Expected % move in the stock for given factor moves (percent; percentage points for the US yield)."""
    if ticker not in betas().index:
        return None
    b = betas().loc[ticker]
    rows = [{"Factor": f, "Factor move": moves.get(f, 0.0),
             "Sensitivity": b[f] if f != "US 10-year yield" else b[f] * 100,
             "Effect on stock %": b[f] * moves.get(f, 0.0) * (100 if f == "US 10-year yield" else 1),
             "Reliable": abs(b["t_" + f]) >= 2} for f in FACTORS]
    return pd.DataFrame(rows)
