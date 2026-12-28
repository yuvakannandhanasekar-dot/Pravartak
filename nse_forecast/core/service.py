"""One set of calculations behind both the pages and the assistant."""
from __future__ import annotations
import re
from functools import lru_cache
import numpy as np
import pandas as pd
from core import data, events, files, live, planner, signals
from core.calendar import future_days
from core.models import MODELS, blend, calibrate, simulate_all, summary, MIN_DAYS

MAX_DAYS = 520


@lru_cache(128)
def params(ticker: str):
    p = calibrate(data.history(ticker)["Close"], data.market_mu(), extra_models=True)
    p.hybrid = hybrid(ticker)
    return p


@lru_cache(1)
def _hybrid():
    return data.table("hybrid").sort_values(["Ticker", "days"]).set_index("Ticker")


def hybrid(ticker: str) -> dict | None:
    """The machine-learning model's predicted percentiles, made from data up to 30 October 2026."""
    h = _hybrid()
    if ticker not in h.index:
        return None
    x = h.loc[[ticker]]
    return {"days": x.days.to_numpy(), "q": x[["p10", "median", "p90"]].to_numpy().T}


def modelled() -> pd.DataFrame:
    c = data.companies()
    return c[c.Days > MIN_DAYS]


def run(ticker: str, end, start_price: float | None = None, start_date=None, n: int = 4000,
        scenario: tuple[str, str] | None = None, strength: float = 1.0, use_files: bool = True) -> dict:
    """Simulate from the start date to `end`. Calibration always uses data up to 30 October 2026 only.
    `use_files` adds what the supplied documents and the reports the user added imply, for a company that has any."""
    p = params(ticker)
    start = pd.Timestamp(start_date or data.CUTOFF)
    fd = future_days(start, end)[:MAX_DAYS]
    if not len(fd):
        raise ValueError("The end date must be a trading day after the start date.")
    extra = imp = None
    if scenario:
        imp = events.expected_impact(ticker, *scenario)
        extra = events.drift_path(imp, len(fd), strength)
    view = files.view(ticker, signals.targets(ticker)) if use_files and files.has(ticker) else None; added = signals.view(ticker) if use_files else None
    if view or added:      # a 12-month target or a year's results say nothing about later days
        add = np.where(np.arange(len(fd)) < 252, sum(v["shift"] for v in (view, added) if v) / 252, 0.0); extra = add if extra is None else extra + add
    sims = simulate_all(p, len(fd), n, s0=start_price, extra=extra)
    sims = {m: x.astype("float32") for m, x in sims.items()}
    pool = blend(sims, 5 * n)
    dates = fd.insert(0, start)
    return {"ticker": ticker, "params": p, "dates": dates, "sims": sims, "all": pool,
            "s0": float(start_price or p.s0), "impact": imp, "files": view, "added": added}


def on_day(r: dict, i: int) -> pd.DataFrame:
    rows = []
    for m, x in [*r["sims"].items(), ("Average of all", r["all"])]:
        q = np.percentile(x[:, i], [10, 50, 90])
        rows.append({"Model": m, "Predicted close": q[1], "Low (10%)": q[0], "High (90%)": q[2],
                     "Change %": 100 * (q[1] / r["s0"] - 1), "Chance of rise %": 100 * float((x[:, i] > r["s0"]).mean())})
    return pd.DataFrame(rows)


def index_of(dates: pd.DatetimeIndex, d) -> int:
    """Index of the first trading day on or after d (the last day if d is beyond the range)."""
    return int(min(dates.searchsorted(pd.Timestamp(d)), len(dates) - 1))


STOP = set("the and of for a an in to is on at what why how when will should price stock stocks share shares company limited ltd india indian "
           "buy sell best day good bad news about tell me did fall fell rise it this that can i my with market nse was were do does from by "
           "happened happen impact history problem problems predict prediction forecast next month week year profit loss if".split())


ALIAS = {"zomato": "ETERNAL.NS", "sbi": "SBIN.NS", "l&t": "LT.NS", "hul": "HINDUNILVR.NS", "ril": "RELIANCE.NS", "airtel": "BHARTIARTL.NS", "m&m": "M&M.NS", "maruti": "MARUTI.NS", "lic": "LICI.NS"}


def find(text: str, limit: int = 5, everyone: bool = False) -> list[str]:
    """Match a symbol or company name inside free text. `everyone` adds companies too new to forecast."""
    c = data.companies() if everyone else modelled()
    text = re.sub(r"\bsbi (card|life)s?\b", lambda m: "SBI" + m[1].upper(), text, flags=re.I)      # not State Bank of India
    toks = re.findall(r"[A-Za-z0-9&\-]+", text)
    hits = [t.upper() + ".NS" for t in toks if t.upper() + ".NS" in c.index and (t.lower() not in STOP) and (t.isupper() or len(t) > 3)]
    big = c.index[c.Nifty500.astype(bool)]   # short symbols typed in lower case, for well-known companies only
    hits += [t.upper() + ".NS" for t in toks if len(t) == 3 and t.lower() not in STOP and t.upper() + ".NS" in big]
    hits = [ALIAS[t.lower()] for t in toks if t.lower() in ALIAS] + hits
    words = [t.lower() for t in toks if t.lower() not in STOP and len(t) > 1]
    if words:
        nm = c.Name.str.lower()
        score = sum(nm.str.contains(rf"\b{re.escape(w)}" + (r"\b" if len(w) <= 4 else ""), regex=True).astype(int) * len(w) for w in words)
        s = score[score >= 3]
        if len(s):
            o = pd.DataFrame({"s": s, "t": c.Turnover_cr.reindex(s.index).fillna(0)}).sort_values(["s", "t"], ascending=False)
            hits += list(o.index[:limit])
    return list(dict.fromkeys(hits))[:limit]


@lru_cache(1)
def accuracy() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(walk-forward scores, unseen Nov-Dec 2026 scores)."""
    def score(b):
        b = b.assign(e=(b["median"] / b.actual - 1).abs() * 100, inside=100.0 * ((b.actual >= b.p10) & (b.actual <= b.p90)),
                     hit=np.where(b["median"] == b.s0, np.nan, 100.0 * (np.sign(b["median"] - b.s0) == np.sign(b.actual - b.s0))))
        b.loc[b.p10.isna(), "inside"] = np.nan
        g = b.groupby(["days", "model"])
        return pd.DataFrame({"Typical error %": g.e.median(), "Right direction %": g.hit.mean(), "Inside 80% range %": g.inside.mean(), "Forecasts": g.size()}).reset_index()
    h = data.table("holdout")
    s = data.table("signals"); s = s[s.days == 21].copy()
    s["actual"] = s.Ticker.map(h.iloc[21])
    nc = s[s.model == "GBM"].assign(model="No change", p10=np.nan, p90=np.nan); nc["median"] = nc.s0
    return score(data.table("backtest")), score(pd.concat([s, nc]).dropna(subset=["actual"]))
