"""Shared widgets and cached calls for the pages."""
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
from core import data, events as E, files, live, service as S, signals


@st.cache_data
def stock_names() -> dict:
    c = S.modelled()
    order = c.sort_values("Turnover_cr", ascending=False).index
    return {t: f"{t[:-3]}: {c.Name[t]}" for t in order}


@st.cache_data(ttl="5m", show_spinner=False)
def since(ticker):
    try:
        return live.since_cutoff(ticker)
    except Exception:
        return pd.Series(dtype=float)


def latest(ticker):
    h = since(ticker)
    return (float(h.iloc[-1]), h.index[-1]) if len(h) else None


@st.cache_data(ttl="10m", show_spinner=False)
def factors():
    try:
        return live.factor_moves()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl="15m", show_spinner=False)
def headlines(name):
    try:
        return live.headlines(name)
    except Exception:
        return None


@st.cache_resource(max_entries=4, show_spinner="Running eight models")
def _run(ticker, end, price, start, scenario, strength, use_files, reports):
    n = 4000 if (end - start).days < 400 else 2400
    return S.run(ticker, end, price, start, n, scenario, strength, use_files)


def run(ticker, end, price, start, scenario, strength, use_files=True):
    return _run(ticker, end, price, start, scenario, strength, use_files, signals.state(ticker))      # worked out again when a report is added, removed or switched off


def sidebar():
    names = stock_names()
    with st.sidebar:
        st.selectbox("Stock", list(names), format_func=names.get, key="stock", bind="query-params",
                     help="Type a company name or NSE symbol. Stocks need at least 120 trading days of history.")
        if not files.has(st.session_state.stock):      # HDFC Bank always starts from 30 October
            st.segmented_control("Start forecasts from", ["Latest price", "30 Oct 2026"], default="Latest price", key="anchor", required=True, persist_state="session",
                                 help="Models only ever learn from prices up to 30 October 2026. This sets the price the forecast begins at.")


def start():
    """(price, date, is_live) that forecasts begin from."""
    t = st.session_state.stock
    if files.has(t):
        st.caption(":material/description: HDFC Bank forecasts start from the 30 October 2026 close and use the files you supplied. Nothing later is given to the models or the assistant.")
        return S.params(t).s0, data.CUTOFF, False
    if st.session_state.anchor == "Latest price":
        lp = latest(t)
        if lp and lp[1] > data.CUTOFF:
            return lp[0], lp[1], True
        st.warning("The latest price could not be loaded, so forecasts start from the 30 October 2026 close.")
    return S.params(t).s0, data.CUTOFF, False


def today() -> dt.date:
    return pd.Timestamp.now("Asia/Kolkata").date()


def scenario_picker(key):
    """Optional event to add to the forecast. Returns (scenario, strength, impact)."""
    opts = [None, *E.scenarios()]
    a, b = st.columns([2, 1], vertical_alignment="bottom")
    s = a.selectbox("Add a possible event", opts, format_func=lambda x: "No event" if x is None else E.label(*x), key=key + "_sc",
                    help="Adds the average move this stock and its industry made after such events, starting on the first forecast day.")
    k = b.slider("Event strength", 25, 200, 100, 25, format="%d%%", key=key + "_st", disabled=s is None, help="100% is the average past move.")
    if s is None:
        return None, 1.0
    i = E.expected_impact(st.session_state.stock, *s)
    st.caption(f"Past average for this kind of event: **{i['d1']:+.1f}%** on the day, **{i['d5']:+.1f}%** after 5 days, **{i['d21']:+.1f}%** after 21 days. "
               f"It draws on {i['own_events']} of this stock's own cases and {i['past_cases']} case{'s' if i['past_cases'] != 1 else ''} across {i['compared_with']}."
               + (" With so few cases, treat it as an illustration." if i["past_cases"] < 3 else ""))
    return s, k / 100


def fan(df, today_name="Predicted (median)", height=380, extra=(), alt="", marks=(), fmt="₹%,.2f", name="80% range", axis="₹%,.0f"):
    """Median line with an 80% range. df has Date, low, mid, high and any `extra` line columns."""
    d = df.assign(width=df.high - df.low); inner = {"q25", "q75"} <= set(df)
    if inner: d["inner"] = d.q75 - d.q25
    band = {"type": "line", "stack": "b", "stackStrategy": "all", "showSymbol": False, "lineStyle": {"width": 0}, "tooltip": {"show": False}, "silent": True}
    mid = {"type": "line", "name": today_name, "showSymbol": False, "lineStyle": {"width": 3}, "encode": {"x": "Date", "y": "mid", "tooltip": ["high", "mid", "low"]}}
    if marks:
        mid["markLine"] = {"symbol": "none", "data": [{"xAxis": str(pd.Timestamp(x).date()), "label": {"formatter": t, "position": "insideEndTop"}} for x, t in marks]}
    opt = {"dataset": {"source": d.rename(columns={})}, "legend": {"data": [today_name, *extra], "top": 0, "bottom": "auto"}, "tooltip": {"trigger": "axis", "valueFormatter": fmt},
           "grid": {"left": 10, "right": 20, "top": 40, "bottom": 10, "containLabel": True},
           "xAxis": {"type": "time"}, "yAxis": {"scale": True, "axisLabel": {"formatter": axis}},
           "series": [mid, {**band, "name": today_name, "encode": {"x": "Date", "y": "low"}},
                      {**band, "name": today_name, "encode": {"x": "Date", "y": "width"}, "areaStyle": {"opacity": 0.16}},
                      *([{**band, "stack": "i", "name": today_name, "encode": {"x": "Date", "y": "q25"}}, {**band, "stack": "i", "name": today_name, "encode": {"x": "Date", "y": "inner"}, "areaStyle": {"opacity": 0.24}}] if inner else []),
                      *[{"type": "line", "name": c, "showSymbol": False, "lineStyle": {"width": 1.6}, "encode": {"x": "Date", "y": c}} for c in extra]]}
    st.echarts_chart(opt, height=height, alt=alt)


def spread(values, now, low, mid, high, now_name, alt):
    """The simulated prices on one day as a smooth hill, with the 80% range shaded and today's price marked."""
    v = np.asarray(values, float); a, b = np.percentile(v, [.7, 99]); a, b = min(a, now), max(b, now); g = np.linspace(a, b, 90); lv = np.log(v[v > 0]); w = 1.06 * lv.std() * len(lv) ** -.2 or .01
    y = np.exp(-.5 * ((np.log(g)[:, None] - lv[:: max(1, len(lv) // 3000)]) / w) ** 2).sum(1) / g; d = pd.DataFrame({"Price": g, "Likelihood": 100 * y / y.max()})
    lab = lambda t, p: {"formatter": t, "position": p, "fontWeight": 600}
    st.echarts_chart({"dataset": {"source": d}, "grid": {"left": 12, "right": 12, "top": 44, "bottom": 8, "containLabel": True}, "tooltip": {"show": False},
        "xAxis": {"type": "value", "min": float(a), "max": float(b), "splitLine": {"show": False}, "axisLabel": {"formatter": "₹%,.0f", "hideOverlap": True}}, "yAxis": {"show": False, "max": 104},
        "series": [{"type": "line", "smooth": True, "showSymbol": False, "silent": True, "lineStyle": {"width": 3}, "areaStyle": {"opacity": .14}, "encode": {"x": "Price", "y": "Likelihood"},
                    "markArea": {"silent": True, "itemStyle": {"opacity": 1}, "data": [[{"xAxis": float(low)}, {"xAxis": float(high)}]]},
                    "markLine": {"silent": True, "symbol": "none", "data": [{"xAxis": float(now), "label": lab(now_name, "end")}]}}]}, height=230, alt=alt)


def bars(df, x, ys, fmt, alt, height=280, flat=False):
    """Bars from a table. `flat` lays them on their side."""
    c, v = {"type": "category", "axisLabel": {"interval": 0} | ({"width": 190, "overflow": "truncate"} if flat else {})}, {"axisLabel": {"formatter": fmt}}
    st.echarts_chart({"dataset": {"source": df[[x, *ys]]}, "legend": {"show": len(ys) > 1, "top": 0, "bottom": "auto"}, "tooltip": {"trigger": "axis", "valueFormatter": fmt}, "grid": {"left": 10, "right": 20, "top": 36 if len(ys) > 1 else 12, "bottom": 8, "containLabel": True},
        "xAxis": v if flat else c, "yAxis": c if flat else v, "series": [{"type": "bar", "name": k, "barMaxWidth": 18 if flat else 40, "encode": {"y": x, "x": k} if flat else {"x": x, "y": k}} for k in ys]}, height=height, alt=alt)


def rs(x, d=0):
    return f"{'-' if x < 0 else ''}₹{abs(x):,.{d}f}"
