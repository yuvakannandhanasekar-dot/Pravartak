import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import ui
from core import data, planner as P, service as S

t = st.session_state.stock
price, d0, is_live = ui.start()
last = (d0 + pd.DateOffset(years=2)).date()
lo = max(ui.today(), d0.date()) if is_live else d0.date()

box = st.container(border=True)
a, b, c = box.columns(3)
qty = int(a.number_input("Number of shares", 1, 10_000_000, 100, key="qty", persist_state="session"))
buy = b.date_input("Buy on", value=lo, min_value=lo, max_value=last - dt.timedelta(days=5), format="DD/MM/YYYY")
sell = c.date_input("Sell on", value=min(max(buy, lo) + dt.timedelta(days=180), last), min_value=buy + dt.timedelta(days=1), max_value=last, format="DD/MM/YYYY")
with box: sc, k = ui.scenario_picker("p")
with st.expander("Charges, target and buy price"):
    x = st.columns(4)
    brk = x[0].number_input("Brokerage % per side", 0.0, 2.5, 0.0, 0.05)
    stt = x[1].number_input("Securities transaction tax % per side", 0.0, 1.0, 0.1, 0.01)
    dp = x[2].number_input("Depository fee per sale, ₹", 0.0, 100.0, 15.34)
    tgt = x[3].number_input("Profit target %", 1.0, 200.0, 15.0, 1.0)
    own = st.number_input("Your own buy price, ₹ (leave empty to use the forecast)", min_value=0.01, value=None, width=360)
    st.caption("Stamp duty, exchange fees and GST are included at standard delivery rates. Capital gains tax is not. Check current rates with your broker.")
costs = P.Costs(brokerage_pct=brk, stt_pct=stt, dp_rs=dp)

r = ui.run(t, pd.Timestamp(sell), price, d0, sc, k)
X, D = r["all"], r["dates"]
i, j = S.index_of(D, buy), len(D) - 1
if i >= j:
    st.error("There is no trading day between those dates. Choose a later sell date."); st.stop()
bp = own if own else (price if i == 0 else None)
e = P.evaluate(X, i, j, qty, costs, bp)

st.subheader(f"{qty:,} shares, bought {D[i]:%d %b %Y}, sold {D[j]:%d %b %Y}")
with st.container(horizontal=True):
    st.metric("You pay" if bp else "Expected to pay", ui.rs(e["invested"]), f"{ui.rs(e['buy_price'], 2)} a share", delta_color="off", delta_arrow="off", border=True, height="stretch")
    st.metric("Typical net profit or loss", ui.rs(e["median"]), f"{e['return_pct']:+.1f}%", border=True, height="stretch", help="Middle outcome after charges, in the weighted blend of all models.")
    st.metric("Chance of any profit", f"{100*e['p_profit']:.0f}%", border=True, height="stretch")
with st.container(horizontal=True):
    st.metric("Bad case (1 in 10)", ui.rs(e["p10"]), "or worse", delta_color="off", delta_arrow="off", border=True, height="stretch", help="One outcome in ten is worse than this.")
    st.metric("Average, 8 in 10 case", ui.rs(e["mean80"]), f"{e['mean80_pct']:+.1f}%", border=True, height="stretch", help="Average net profit or loss after charges across the middle eight in ten outcomes. The best and worst tenth are left out. Real results can still fall outside.")
    st.metric("Good case (1 in 10)", ui.rs(e["p90"]), "or better", delta_color="off", delta_arrow="off", border=True, height="stretch", help="One outcome in ten is better than this.")
st.caption(f"In 8 of 10 simulations the result is between {ui.rs(e['p10'])} and {ui.rs(e['p90'])}. Charges of about {ui.rs(e['charges'])} are already taken off." + (" Includes the small effect of the reports added for this company." if r["added"] else ""))

st.subheader("Projected profit or loss")
with st.container(horizontal=True, horizontal_alignment="distribute"):
    shown = st.segmented_control("Show", ["Combined range", "Each model"], default="Combined range", key="p_view", required=True, label_visibility="collapsed")
    unit = st.segmented_control("Measure in", ["₹", "%"], default="₹", key="p_unit", required=True, label_visibility="collapsed")
pct = unit == "%"; k_ = 100 / e["invested"] if pct else 1.0
G = P.projection(X, i, j, qty, costs, bp) * k_
G.insert(0, "Date", D[i:j + 1].astype("datetime64[ns]")); G["Break-even"] = 0.0
lines = ["Break-even"]
if shown == "Each model":
    for m in (pick := st.pills("Models to show", list(r["sims"]), selection_mode="multi", default=[m for m in ("GBM", "Regime", "Hybrid") if m in r["sims"]], key="p_models")):
        G[m] = P.projection(r["sims"][m], i, j, qty, costs, bp).mid * k_
    lines += pick
say = (lambda v: f"{v * k_:+.1f}%") if pct else ui.rs
ui.fan(G, today_name="Typical net profit", extra=lines, fmt="%+.1f%%" if pct else "₹%,.0f", axis="%+.0f%%" if pct else "₹%,.0f",
       alt=f"Net profit or loss by sell day, from {D[i]:%d %b %Y} to {D[j]:%d %b %Y}. It ends at {say(e['median'])}, with a likely range of {say(e['p10'])} to {say(e['p90'])}")
st.caption(f"Net result after charges if you sell on that day. The outer band is the likely range (8 in 10), from **{say(e['p10'])}** to **{say(e['p90'])}** on the last day. The inner band is the middle half of outcomes. Below the break-even line is a loss.")

bs, bb = P.best_sell(X, i, qty, costs, bp), P.best_buy(X, 0, j)
hit = P.target_hit(X, i, j, tgt, bp)
drop = P.target_hit(X, i, j, -tgt, bp)
st.subheader("The models' better days")
u, v = st.columns(2)
with u.container(border=True, height="stretch"):
    st.markdown(f"**Sell: {D[bs['i']]:%a %d %b %Y}**")
    if bs["median"] <= 0:
        st.write(f"No day in this window has a typical profit. The least bad typical result is {ui.rs(bs['median'])}.")
    else:
        st.write(f"Typical profit {ui.rs(bs['median'])}, with a {100*bs['p_profit']:.0f}% chance of any profit.")
    st.caption("This is the end of your window because the models assume slow average growth, so waiting always looks slightly better. It is not a timing signal." if bs["at_end"]
               else "This day comes from the event you added and the models' growth estimate.")
with v.container(border=True, height="stretch"):
    st.markdown(f"**Buy: {D[bb['i']]:%a %d %b %Y}**")
    if bb["i"] == 0:
        st.write("No later day has a lower typical price than the first day.")
        st.caption("With growth assumed, waiting is not expected to help on average. Real prices will still dip on many paths.")
    else:
        st.write(f"Typical price {ui.rs(bb['price'], 2)}, {bb['saving_pct']:.1f}% below the first day. Waiting was cheaper in {100*bb['p_cheaper']:.0f}% of simulations.")
        st.caption("A small saving with a chance near 50% is no better than a coin toss.")
with st.container(border=True):
    st.markdown(f"**Selling at a target instead of a date.** The close reaches **+{tgt:.0f}%** ({ui.rs(e['buy_price']*(1+tgt/100), 2)}) at some point in **{100*hit['p']:.0f}%** of simulations"
                + (f", typically around {D[hit['i']]:%d %b %Y}" if hit["i"] else "") + f". It falls **{tgt:.0f}%** below the buy price at some point in **{100*drop['p']:.0f}%**.")

st.subheader("By model")
T = pd.DataFrame([{"Model": m, **P.evaluate(x, i, j, qty, costs, bp)} for m, x in r["sims"].items()])
T["p_profit"] *= 100
rup = lambda l: st.column_config.NumberColumn(l, format="₹%,.0f")
st.dataframe(T[["Model", "sell_price", "median", "mean80", "p10", "p90", "p_profit"]], hide_index=True, alt="Profit or loss by model", column_config={
    "sell_price": st.column_config.NumberColumn("Predicted sell price", format="₹%,.2f"), "median": rup("Typical net profit"), "mean80": rup("Average, 8 in 10 case"), "p10": rup("Bad case"), "p90": rup("Good case"),
    "p_profit": st.column_config.NumberColumn("Chance of profit", format="%.0f%%")})
