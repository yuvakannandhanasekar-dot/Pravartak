import numpy as np
import pandas as pd
import streamlit as st
import ui
from core import data, events as E, files

t = st.session_state.stock
co = data.companies().loc[t]
st.subheader("What the economy is doing now")
with st.skeleton(height=230):
    fm = ui.factors()
    if fm.empty:
        st.warning("Live economy data could not be loaded.")
    else:
        fx = E.factor_effect(t, dict(zip(fm.Factor, fm.Move)))
        if fx is None:
            st.info("This stock has under 60 weeks of history, too little to measure its links to the economy.")
        else:
            f = fx.merge(fm[["Factor", "Now"]], on="Factor")
            tot = f.loc[f.Reliable, "Effect on stock %"].sum()
            st.write(f"Over the last five sessions, moves with a statistically reliable link imply about **{tot:+.1f}%** for this stock.")
            f["Reliable"] = f.Reliable.map({True: "Yes", False: "No"})
            st.dataframe(f[["Factor", "Now", "Factor move", "Sensitivity", "Effect on stock %", "Reliable"]], hide_index=True, alt="Live economy moves and their implied effect on the stock", column_config={
                "Now": st.column_config.NumberColumn("Level now", format="%,.2f"), "Factor move": st.column_config.NumberColumn("5-session move", format="%+.2f", help="Percent; percentage points for the US yield."),
                "Sensitivity": st.column_config.NumberColumn(format="%.2f", help="Stock move in % for a 1% rise in the factor (1 point for the US yield), with the other factors held still."),
                "Effect on stock %": st.column_config.NumberColumn("Implied effect", format="%+.2f%%"), "Reliable": st.column_config.TextColumn("Reliable link?")})

st.subheader("What happened in 2026")
y = E.trend_2026(t)
if y is None:
    st.write("There are too few 2026 prices for this stock.")
else:
    with st.container(horizontal=True):
        st.metric(f"{y['from']:%d %b} to 30 Oct 2026", f"{y['year']:+.1f}%", border=True)
        st.metric("Compared with Nifty 50", f"{y['vs_nifty']:+.1f} points", border=True)
        if pd.notna(y["october"]):
            st.metric("October alone", f"{y['october']:+.1f}%", border=True)
        st.metric("Worst fall from a high", f"{y['worst_fall']:.1f}%", border=True)
    if y.get("industry_year") is not None:
        st.write(f"The middle stock in {y['industry']} moved {y['industry_year']:+.1f}%.")
    if y["reason"]:
        fit = {"Yes": "The price moved the way this suggests.", "No": "**The price did not move the way this suggests**, compared with the Nifty."}.get(y["agrees"], "It does not say which way the price should have moved.")
        st.info(f"{y['reason']}. {fit}", title="Reason given in the 2026 trend report")

if files.has(t):
    st.subheader("From the files you supplied")
    st.dataframe(files.events(t).sort_values("date", ascending=False), hide_index=True, alt="Dated events from the supplied files", column_config={
        "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"), "title": "Event", "what_happened": st.column_config.TextColumn("What happened", width="large")})
    n = lambda l: st.column_config.NumberColumn(l, format="%,.0f")
    st.dataframe(files.quarters(t)[::-1].drop(columns=["ended", "known"]), hide_index=True, alt="Quarterly results from the supplied files", column_config={
        "quarter": "Quarter", "nii_bn": n("Net interest income"), "net_profit_bn": n("Net profit"), "provisions_bn": n("Provisions"), "advances_bn": n("Loans"), "deposits_bn": n("Deposits"), "gross_npa_pct": st.column_config.NumberColumn("Gross bad loans", format="%.2f%%")})
    st.caption("Amounts in ₹ billion. The files do not give the gross bad-loan ratio for Q3 FY26.")

st.subheader("Headlines in the past 30 days")
with st.skeleton(height=200):
    h = ui.headlines(co.Name)
    if h is None:
        st.warning("Headlines could not be loaded.")
    elif h.empty:
        st.write("No headlines found.")
    else:
        g = h[h.Type.notna()]
        for (c, d), n in g.groupby(["Type", "Direction"]).size().items():
            if (c, d) in E.scenarios():
                i = E.expected_impact(t, c, d)
                st.info(f"Similar past events moved stocks like this **{i['d5']:+.1f}%** over 5 days on average ({i['past_cases']} past case{'s' if i['past_cases'] != 1 else ''}).", title=f"{n} headline{'s' if n > 1 else ''} may be about: {E.label(c, d).lower()}")
        st.dataframe(h.assign(Type=h.Type.fillna("")), hide_index=True, height=260, alt="Recent headlines", column_config={
            "Date": st.column_config.DateColumn(format="DD MMM", width="small"), "Headline": st.column_config.TextColumn(width="large"), "Direction": None,
            "Type": st.column_config.TextColumn("Possible problem", help="Guessed from words in the headline. Read the story before relying on it."), "Link": st.column_config.LinkColumn(display_text="Open", width="small")})

st.subheader("Drift caused by each kind of event")
rows = []
for c, d in E.scenarios():
    i = E.expected_impact(t, c, d)
    rows.append({"Event": E.label(c, d), "1 day": i["d1"], "5 days": i["d5"], "21 days": i["d21"], "Own cases": i["own_events"], "Past cases": i["past_cases"], "Compared with": i["compared_with"]})
R = pd.DataFrame(rows).sort_values("5 days")
st.caption("The chart shows the five-day move. The table adds one day and 21 days.")
ui.bars(R[::-1], "Event", ["5 days"], "%+.1f%%", "Average five-day move after each kind of event, worst at the bottom", 60 + 27 * len(R), flat=True)
pc = st.column_config.NumberColumn(format="%+.1f%%")
st.dataframe(R, hide_index=True, height="content", alt="Average move after each kind of event", column_config={"1 day": pc, "5 days": pc, "21 days": pc})
st.caption("Average move beyond the stock's normal drift. The stock's own cases are blended with its industry's. Add any of these to a forecast or plan on the other pages.")

st.subheader("Past events and what this stock did")
I = E.impacts(); I = I[I.Ticker == t].sort_values("date", ascending=False)
st.dataframe(I[["date", "title", "category", "what_happened", "d1", "d5", "d21", "d63"]], hide_index=True, alt="Known events with this stock's measured moves", column_config={
    "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"), "title": "Event", "category": "Kind", "what_happened": st.column_config.TextColumn("What happened", width="large"),
    **{c: st.column_config.NumberColumn(l, format="%+.1f%%") for c, l in {"d1": "1 day", "d5": "5 days", "d21": "21 days", "d63": "63 days"}.items()}})

st.subheader("Sudden one-day moves the market does not explain")
s = E.shocks(); s = s[s.Ticker == t].sort_values("Date", ascending=False)
if s.empty:
    st.write("None found for this stock.")
else:
    s["note"] = np.where(s.near_event.notna(), "Around: " + s.near_event.fillna(""), np.where(s.corp_action, "Dividend or split that day", "Cause not recorded"))
    st.dataframe(s[["Date", "move", "nifty", "volume_x", "after_21d", "note"]], hide_index=True, alt="Large one-day shocks", column_config={
        "Date": st.column_config.DateColumn(format="DD MMM YYYY"), "move": st.column_config.NumberColumn("Stock", format="%+.1f%%"), "nifty": st.column_config.NumberColumn("Nifty", format="%+.1f%%"),
        "volume_x": st.column_config.NumberColumn("Volume vs normal", format="%.1fx"), "after_21d": st.column_config.NumberColumn("Next 21 days vs market", format="%+.1f%%"), "note": "What was happening"})
    st.caption("Found automatically: moves of over 6% beyond the market and over four times the stock's usual daily swing. Some early ones may be data errors.")
