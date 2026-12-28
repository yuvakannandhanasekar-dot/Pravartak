import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import ui
from core import data, diary, files, service as S, signals
from core.advanced import STATES
from core.models import LABELS, summary

t = st.session_state.stock
price, d0, is_live = ui.start()
name = data.companies().Name[t]

with st.container(border=True):
    pick, what = st.columns([2, 3], gap="large")
with pick:
    mode = st.segmented_control("Choose the day by", ["Date", "Duration"], default="Date", key="f_mode", required=True)
    last = (d0 + pd.DateOffset(years=2)).date()
    first = (d0 + pd.Timedelta(days=1)).date()
    if mode == "Date":
        end = st.date_input("Closing price on", value=min(d0.date() + dt.timedelta(days=90), last), min_value=first, max_value=last, format="DD/MM/YYYY", width=260)
    else:
        a, b = st.columns(2, width=420)
        n = a.number_input("Length", 1, 730, 3)
        u = b.selectbox("Unit", ["days", "weeks", "months", "years"], index=2)
        end = min((d0 + pd.DateOffset(**{u: int(n)})).date(), last)
    with what: sc, k = ui.scenario_picker("f")
    view, added = files.view(t, signals.targets(t)) if files.has(t) else None, signals.view(t)
    use = what.toggle("Include the company's reports", value=True, key="f_files", help="Brokers' 12-month targets and sales growth from the reports added on the Company files page. They count for little, because that is what past data supports.") if view or added else True

try:
    r = ui.run(t, pd.Timestamp(max(end, first)), price, d0, sc, k, use)
except ValueError as e:
    st.error(str(e)); st.stop()
day = r["dates"][-1]
T = S.on_day(r, -1); A = T.iloc[-1]
if day.date() != end:
    st.info(f"{end:%d %b %Y} is not a trading day (or is past the two-year limit). Showing {day:%a %d %b %Y}.")

st.subheader(f"Where {t[:-3]} could close on {day:%d %b %Y}")
u, v = st.columns([2, 3], gap="large", vertical_alignment="center")
with u:
    st.metric("Likely range (8 in 10)", f"{ui.rs(A['Low (10%)'])} to {ui.rs(A['High (90%)'])}", help="Eight in ten simulated prices fall inside this range.")
    m1, m2 = st.columns(2)
    m1.metric("Predicted close", ui.rs(A["Predicted close"]), f"{A['Change %']:+.1f}%", help="Middle of the weighted blend of all models.")
    m2.metric("Chance of a rise", f"{A['Chance of rise %']:.0f}%")
with v:
    ui.spread(r["all"][:, -1], price, A["Low (10%)"], A["Predicted close"], A["High (90%)"], f"{'Latest' if is_live else '30 Oct'} {ui.rs(price)}",
              f"Simulated prices on {day:%d %b %Y}: eight in ten fall between {ui.rs(A['Low (10%)'])} and {ui.rs(A['High (90%)'])}, against {ui.rs(price)} now")
    st.caption("Taller means more likely. The shaded band is the likely range.")

if sc is None and day.date() > ui.today():      # what-if events are not forecasts, and a past day proves nothing
    try:
        diary.save(t, d0, price, day, A["Low (10%)"], A["Predicted close"], A["High (90%)"], A["Chance of rise %"] / 100, bool(view or added) and use)
        st.caption(":material/menu_book: Saved in the Diary, to be scored after that date.")
    except OSError:
        st.caption("This forecast could not be saved in the Diary.")

s = summary(r["all"])
F = pd.DataFrame({"Date": r["dates"].astype("datetime64[ns]"), "low": s.p10, "mid": s["median"], "high": s.p90, "q25": s.p25, "q75": s.p75})
h = data.history(t)["Close"].loc["2026-05-01":]
st.subheader("The path from here")
shown = st.segmented_control("Show", ["Combined range", "Each model"], default="Combined range", key="f_view", required=True, label_visibility="collapsed")
extra = ["Actual"]
if shown == "Each model":
    show = st.pills("Models to show", list(r["sims"]), selection_mode="multi", default=[m for m in ("GBM", "Regime", "Hybrid") if m in r["sims"]], key="f_models")
    for m in show:
        F[m] = summary(r["sims"][m])["median"]
    extra += show
hist = pd.DataFrame({"Date": h.index, "Actual": h.to_numpy()})
new = ui.since(t)
if len(new):
    c = "Actual since 30 Oct (models never saw it)"
    extra.append(c)
    F = pd.merge(F, pd.DataFrame({"Date": new.index.astype("datetime64[ns]"), c: new.to_numpy()}), on="Date", how="outer").sort_values("Date")
F["Date"] = F.Date.astype("datetime64[ns]")
ui.fan(pd.concat([hist, F], ignore_index=True), extra=extra, marks=[(d0, "Forecast starts")],
       alt=f"{name}: actual closes, then a predicted range of {ui.rs(A['Low (10%)'])} to {ui.rs(A['High (90%)'])} by {day:%d %b %Y}")

if view or added:
    with st.expander("How the reports change this forecast", expanded=True):
        other = float(np.median(ui.run(t, pd.Timestamp(max(end, first)), price, d0, sc, k, not use)["all"][:, -1])); a, b = (other, A["Predicted close"]) if use else (A["Predicted close"], other)
        st.markdown(f"""
| Predicted close, {day:%d %b %Y} | |
|---|---|
| Without the reports | {ui.rs(a, 2)} |
| With the reports | {ui.rs(b, 2)} |""")
        if view: st.markdown(f"""
- **What brokers say now:** targets of {', '.join(f"{ui.rs(r_.target)} ({r_.broker})" for r_ in view['now'].itertuples())}, against a close of {ui.rs(price, 2)}.
- **How past targets did:** a year later, the price was on average {-100*np.expm1(view['bias']):.0f}% below the target, and often much further off in either direction. That is from only {view['cases']} separate months, so it is a rough guide.
- **Result:** the targets get {100*view['weight']:.0f}% of the weight. Assumed growth goes from {100*view['before']:+.1f}% to {100*view['after']:+.1f}% a year, for the first 12 months only.

This step cannot be tested properly with one company's few reports. Results, bad loans and the change of chief executive are in the records and the assistant's answers. They do not move the price directly, because there is no measured link to base it on.""")
        if added:
            if T_ := added["targets"]: st.markdown(f"- **Target prices:** {', '.join(ui.rs(x['target']['price']) + ' (' + x['title'] + ', page ' + str(x['target']['page']) + ')' for x in T_)}. Past targets missed by about 8% on average and often by far more, so {'this gets' if len(T_) == 1 else 'these get'} {100*added['weight']:.0f}% of the weight: **{100*added['by_target']:+.2f} points a year**.")
            if x := added["sales"]: g = x["sales"]; st.markdown(f"- **Sales growth:** {100*g['growth']:+.1f}% in the period to {pd.Timestamp(g['ended']):%d %b %Y} ({x['title']}, page {g['page']}), against about {100*signals.link()['typical_growth']:.0f}% at a typical company: **{100*added['by_sales']:+.2f} points a year**.")
            st.markdown(f"- **Result:** assumed growth goes from {100*added['before']:+.2f}% to {100*added['after']:+.2f}% a year, for the first 12 months only.")
            st.caption("The effect is small on purpose. In past tests, sales growth said very little about later returns and did not make forecasts more accurate." + (" How far targets miss is measured on HDFC Bank's old reports, the only ones at hand." if added["targets"] else ""))

st.subheader("By model")
T["Model"] = T.Model.map(lambda m: LABELS.get(m, m))
st.dataframe(T, hide_index=True, alt="Predicted close, range and chance of a rise for each model", column_config={
    **{c: st.column_config.NumberColumn(format="₹%,.2f") for c in ["Predicted close", "Low (10%)", "High (90%)"]},
    "Change %": st.column_config.NumberColumn(format="%+.1f%%"), "Chance of rise %": st.column_config.NumberColumn(format="%.0f%%")})
st.warning("In past tests, the blend did not beat simply assuming the price stays the same. Rely on the range, not the single price. See the Accuracy page.")

p = r["params"]
with st.expander("What the models learned from this stock"):
    st.markdown(f"""
- **Growth:** the stock's own past three years gave {100*p.raw_mu_log:+.1f}% a year. That figure is mostly noise, so it gets {100*p.weight:.0f}% of the weight and the market's ten-year growth ({100*data.market_mu():.1f}%) gets the rest: **{100*p.mu_log:+.1f}% a year**.
- **Volatility:** {100*p.sigma:.0f}% a year.
- **Merton jumps:** about {p.lam:.1f} unusually large days a year, averaging {100*p.mu_j:+.1f}%.
- **Heston:** volatility is now {100*p.v0**.5:.0f}% and is pulled towards {100*p.theta**.5:.0f}%.
- **ARIMA:** order {p.arma['order']}{', a random walk: no pattern in past prices was worth using' if p.arma['order'] == (0, 1, 0) else ''}.
- **GARCH:** a typical daily swing is now {100*p.garch['now']**.5:.1f}%, against {100*p.garch['long']**.5:.1f}% in the long run.
- **Regime on 30 October 2026:** {', '.join(f"{100*v:.0f}% {k.lower()}" for k, v in zip(STATES, p.regime['now']))}.
- **Machine-learning hybrid:** """ + (f"its middle three-month prediction from 30 October is {100*np.expm1(p.hybrid['q'][1][2]):+.1f}%. It gets half the weight in the blend." if p.hybrid else "not available for this stock."))
out = pd.DataFrame({"Date": r["dates"].date, "Low 10%": s.p10, "Median": s["median"], "High 90%": s.p90, **{m: summary(r["sims"][m])["median"] for m in r["sims"]}}).round(2)
st.download_button("Download daily forecast", out.to_csv(index=False), f"{t[:-3]}_forecast.csv", "text/csv", icon=":material/download:")
