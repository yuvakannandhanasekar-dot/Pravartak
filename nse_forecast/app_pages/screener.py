import streamlit as st
from core import data
from core.models import MODELS

H = {"1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252}


@st.cache_data
def table(days, model):
    s = data.table("signals"); s = s[s.days == days]
    if model == "Average of all":
        s = s[s.model == "Average of all"].copy()
    else:
        s = s[s.model == model].copy()
    s = s.join(data.companies()[["Name", "Industry", "Turnover_cr", "Nifty500"]], on="Ticker")
    s["chg"] = 100 * (s["median"] / s.s0 - 1); s["down"] = 100 * (s.p10 / s.s0 - 1); s["up"] = 100 * (s.p90 / s.s0 - 1)
    s["p_up"] *= 100; s["sigma"] *= 100; s["Symbol"] = s.Ticker.str[:-3]
    return s


st.write("Every stock's forecast from its 30 October 2026 close, using data up to that day only.")
a, b = st.columns(2)
hz = a.segmented_control("Period", list(H), default="3 months", required=True)
md = b.selectbox("Model", ["Average of all", *MODELS])
c, d, e = st.columns([2, 2, 1], vertical_alignment="bottom")
q = c.text_input("Find a company or symbol")
ind = d.multiselect("Industry (Nifty 500 stocks only)", sorted(data.companies().Industry.dropna().unique()))
liq = e.toggle("Hide thinly traded", True, help="Hides stocks trading under ₹1 crore a day.")
s = table(H[hz], md)
if q: s = s[s.Name.str.contains(q, case=False, regex=False) | s.Symbol.str.contains(q, case=False, regex=False)]
if ind: s = s[s.Industry.isin(ind)]
if liq: s = s[s.Turnover_cr >= 1]
s = s.sort_values("Turnover_cr", ascending=False)[["Symbol", "Name", "Industry", "s0", "median", "chg", "p_up", "down", "up", "sigma", "Turnover_cr"]]
if len(s):
    st.subheader("Calm to jumpy, bad case to good case")
    z = s[["Symbol", "sigma", "down", "up"]].rename(columns={"sigma": "Yearly volatility %", "down": "Bad case", "up": "Good case"}).head(400)
    st.echarts_chart({"dataset": {"source": z}, "legend": {"top": 0, "bottom": "auto"}, "tooltip": {"trigger": "item"}, "grid": {"left": 10, "right": 24, "top": 40, "bottom": 28, "containLabel": True},
        "xAxis": {"type": "value", "scale": True, "name": "Yearly volatility", "nameLocation": "middle", "nameGap": 28, "axisLabel": {"formatter": "%.0f%%"}}, "yAxis": {"axisLabel": {"formatter": "%+.0f%%"}},
        "series": [{"type": "scatter", "name": c, "symbolSize": 7, "itemStyle": {"opacity": .65}, "encode": {"x": "Yearly volatility %", "y": c, "tooltip": ["Symbol", "Yearly volatility %", c]}} for c in ("Good case", "Bad case")]},
        height=320, alt="Each stock's bad and good case against its yearly volatility: the jumpier the stock, the wider the gap")
    st.caption(f"The {min(400, len(s))} most traded stocks in your selection. Jumpier stocks have wider ranges in both directions.")
st.caption(f"{len(s):,} stocks. Differences in predicted change are small next to the ranges, so do not read this as a ranking of what to buy.")
pc = lambda l, h=None: st.column_config.NumberColumn(l, format="%+.1f%%", help=h)
st.dataframe(s, hide_index=True, height=560, alt="Forecast for every stock", column_config={
    "s0": st.column_config.NumberColumn("Close 30 Oct", format="₹%,.2f"), "median": st.column_config.NumberColumn("Predicted close", format="₹%,.2f"), "chg": pc("Predicted change"),
    "p_up": st.column_config.NumberColumn("Chance of rise", format="%.0f%%"), "down": pc("Bad case", "One outcome in ten is worse."), "up": pc("Good case", "One outcome in ten is better."),
    "sigma": st.column_config.NumberColumn("Yearly volatility", format="%.0f%%"), "Turnover_cr": st.column_config.NumberColumn("Daily trading, ₹ crore", format="%,.1f")})
st.download_button("Download this table", s.to_csv(index=False), "nse_forecasts.csv", "text/csv", icon=":material/download:")
