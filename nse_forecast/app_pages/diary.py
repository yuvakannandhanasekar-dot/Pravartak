import pandas as pd
import streamlit as st
import ui
from core import data, diary

t = st.session_state.stock
st.write("Forecasts are written down here before their date arrives, then scored once against the real price. A saved forecast is never changed.")
if m := st.session_state.pop("d_msg", None):
    (st.success if m[0] else st.warning)(m[1])
d = diary.entries(); due = diary.due(d); wait = d[(d.status == "waiting") & ~d.index.isin(due.index)]; nxt = wait.target.min() if len(wait) else None

with st.container(horizontal=True):
    st.metric("Waiting for their date", f"{len(wait):,}", border=True)
    st.metric("Ready to score", f"{len(due):,}", border=True)
    st.metric("Scored", f"{int((d.status == 'scored').sum()):,}", border=True)
    st.metric("Next date", f"{nxt:%d %b %Y}" if nxt is not None else "None", border=True)

if len(due):
    n = due.ticker.nunique()
    if st.button(f"Score {len(due):,} forecast{'s' if len(due) != 1 else ''}", type="primary", icon=":material/fact_check:", help="Fetches closing prices from Yahoo Finance. They are used only for scoring." + (" This can take a few minutes." if n > 300 else "")):
        bar = st.progress(0., "Fetching closing prices")
        try:
            r = diary.score(on_step=lambda x: bar.progress(x, "Fetching closing prices"))
            st.session_state.d_msg = (True, f"Scored {r['scored']:,}." + (f" {r['waiting']:,} have no price yet, so try again later." if r["waiting"] else "") + (f" {r['no_price']:,} never got a price, for example because trading stopped." if r["no_price"] else ""))
        except Exception:
            st.session_state.d_msg = (False, "The closing prices could not be fetched. Anything already scored is kept. Check your internet connection and try again.")
        st.rerun()

st.subheader("How the forecasts did")
R = diary.results(d)
if len(R):
    R["set"] = R.set.map({"start": "Every stock", "mine": "Your forecasts"})
    st.dataframe(R, hide_index=True, alt="Diary scores by length", column_config={"set": "Set", "length": "Length", "forecasts": st.column_config.NumberColumn("Scored", format="%,d"), "dates": st.column_config.NumberColumn("Separate dates", help="Stocks move together, so many forecasts for one date count as little more than one test."),
        "error": st.column_config.NumberColumn("Typical error", format="%.1f%%", help="Half of forecasts missed by less than this."), "no_change": st.column_config.NumberColumn("Error, no change", format="%.1f%%", help="The error from assuming the price stays the same."),
        "inside": st.column_config.NumberColumn("Real price in range", format="%.0f%%", help="Ideal is 80%.")})
    st.caption("Stocks move together, so results from only a few dates can be luck.")
else:
    st.info("Nothing has been scored yet." + (f" The first forecasts can be scored after {nxt:%d %B %Y}." if nxt is not None and not len(due) else ""))

CFG = {"Stock": "Stock", **{c: st.column_config.DateColumn(c, format="DD MMM YYYY") for c in ("Saved", "Start", "Forecast for")}, **{c: st.column_config.NumberColumn(c, format="₹%,.2f") for c in ("Start price", "Predicted", "Low (10%)", "High (90%)", "Real price")}}


def table(x, alt):
    r = pd.Series("Waiting", x.index).mask(x.status == "no price", "No price").mask((x.status == "scored") & x.actual.between(x.low, x.high), "In range").mask((x.status == "scored") & ~x.actual.between(x.low, x.high), "Missed")
    st.dataframe(pd.DataFrame({"Stock": x.ticker.str[:-3], "Forecast for": x.target, "Predicted": x.mid, "Low (10%)": x.low, "High (90%)": x.high, "Real price": x.actual.astype(float), "Result": r, "Start price": x.s0, "Start": x.start, "Saved": x.made}), hide_index=True, alt=alt, column_config=CFG)


st.subheader("Your forecasts")
mine = d[d.set == "mine"].sort_values("made", ascending=False)
if len(mine):
    table(mine, "Forecasts saved from the Forecast page")
else:
    st.write("None yet. Forecasts you look at on the Forecast page are saved here.")

a = d[d.set == "start"]
if len(a):
    st.subheader(f"Locked for every stock: {data.companies().Name[t]}")
    x = a[a.ticker == t].sort_values("target")
    if len(x): table(x, "Locked forecasts for the selected stock")
    st.caption(f"{len(a):,} forecasts for {a.ticker.nunique():,} stocks, locked on {a.made.iloc[0]:%d %B %Y}. They start from the 30 October 2026 close, so part of their period had already passed, but no later price was used to make them. Choose another stock in the sidebar to see its own.")
