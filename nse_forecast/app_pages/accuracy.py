import json
import streamlit as st
from core import data, service as S

a, b = S.accuracy()
a = a[a.model != "Previous average"]
g = b.set_index("model")
st.write("**The blend of models still does not predict the price better than assuming no change.** The machine-learning hybrid comes closest. What they do reasonably well is say how wide the outcome could be.")


def show(d, alt):
    st.dataframe(d.drop(columns="days"), hide_index=True, alt=alt, column_config={"model": "Model", "Typical error %": st.column_config.NumberColumn("Typical error", format="%.1f%%", help="Half of forecasts missed by less than this."),
        "Right direction %": st.column_config.NumberColumn("Right direction", format="%.0f%%", help="50% is a coin toss."), "Inside 80% range %": st.column_config.NumberColumn("Real price inside 80% range", format="%.0f%%", help="Ideal is 80%."),
        "Forecasts": st.column_config.NumberColumn(format="%,d")})


st.subheader("Past dates, 2018 to 2026")
hz = st.segmented_control("Forecast length", [21, 63, 126], default=63, format_func={21: "1 month", 63: "3 months", 126: "6 months"}.get, required=True)
d = a[a.days == hz].sort_values("Typical error %")
st.echarts_chart({"dataset": {"source": d[["model", "Typical error %"]]}, "tooltip": {"valueFormatter": "%.1f%%"}, "xAxis": {"type": "category", "axisLabel": {"interval": 0, "width": 62, "overflow": "break"}}, "yAxis": {"axisLabel": {"formatter": "%.0f%%"}},
                  "grid": {"left": 10, "right": 10, "top": 20, "bottom": 10, "containLabel": True},
                  "series": [{"type": "bar", "barMaxWidth": 56, "label": {"show": True, "position": "top", "formatter": "%.1f%%"}, "encode": {"x": "model", "y": "Typical error %"}}]},
                 height=260, alt="Typical forecast error by model; no change and the hybrid have the lowest errors")
show(d, "Backtest scores")
st.caption("At 12 past dates, each model was fitted to earlier prices only and compared with what followed, for 240 randomly chosen stocks. Only stocks still listed today are included, which makes results look slightly better than they were.")
st.subheader("Prices the models never saw: 30 October to 2 December 2026")
show(b, "Scores on unseen prices")
h = data.table("holdout")
st.caption(f"All {int(b.Forecasts.max()):,} modelled stocks, one month ahead. {100*float((h.iloc[21] > h.iloc[0]).mean()):.0f}% of stocks rose in this month, which flatters any model that expects growth. One month is a single test, not proof.")

st.subheader("Did the newer models help?")
n = json.loads((data.DATA / "blend_test.json").read_text())
st.write("GARCH, regime switching and a machine-learning hybrid were added to the first five models. The blend's settings were chosen on dates up to June 2024. These are the results on later dates, December 2024 to April 2026.")
st.dataframe([{"Forecast length": l, "Error before": n[d]["Previous average"]["error"], "Error now": n[d]["Average of all"]["error"], "No change": n[d]["No change"]["error"],
               "In range before": n[d]["Previous average"]["inside"], "In range now": n[d]["Average of all"]["inside"]} for d, l in (("21", "1 month"), ("63", "3 months"), ("126", "6 months"))],
             hide_index=True, alt="Error and range accuracy before and after adding the newer models", column_config={
                 **{c: st.column_config.NumberColumn(format="%.1f%%") for c in ("Error before", "Error now", "No change")}, **{c: st.column_config.NumberColumn(format="%.0f%%", help="Ideal is 80%.") for c in ("In range before", "In range now")}})
u, g = n["unseen"], n["hybrid_macro"]["63"]
st.write(f"**In November 2026, a month nobody tuned on, the new blend was not better:** its error was {u['new']['error']:.1f}% against {u['previous']['error']:.1f}% before, and its combined score was {100*(u['new']['score']/u['previous']['score']-1):+.0f}% (lower is better). "
         f"Adding macro features to the hybrid made it worse, with a three-month error of {g['with']:.1f}% against {g['without']:.1f}% without them, so the app leaves them out.")

st.subheader("Would a more cautious price or resized ranges help?")
c = json.loads((data.DATA / "calibration_test.json").read_text()); L = (("21", "1 month"), ("63", "3 months"), ("126", "6 months"))
st.write(f"**No, so the forecasts were left as they are.** This larger test used a date every quarter since 2015. Settings were chosen on {c['tune_dates']} dates up to June 2024, then checked on {c['check_dates']} later ones. "
         "The older dates gave no support for pulling the middle price towards today's price. Resizing the ranges made them worse on the later dates.")
st.dataframe([{"Forecast length": l, "Ranges now": c[d]["now"]["check"]["range_loss"], "Ranges resized": c[d]["ranges_by_stock"]["check"]["range_loss"], "Error, blend": c[d]["all_dates"]["error"], "Error, no change": c[d]["all_dates"]["error_no_change"], "In range": c[d]["all_dates"]["inside"]} for d, l in L],
             hide_index=True, alt="Range scores before and after resizing, and the blend against no change on all quarterly dates", column_config={
                 **{k: st.column_config.NumberColumn(format="%.2f", help="Penalty for ranges that are too wide or that miss. Lower is better. Later dates only.") for k in ("Ranges now", "Ranges resized")},
                 **{k: st.column_config.NumberColumn(format="%.1f%%", help="Typical error on all quarterly dates.") for k in ("Error, blend", "Error, no change")}, "In range": st.column_config.NumberColumn(format="%.0f%%", help="All quarterly dates. Ideal is 80%.")})
w = c["63"]["all_dates"]
st.caption(f"Ranges fail together when the whole market jumps. From {data.pd.Timestamp(w['worst_date']):%d %B %Y}, only {w['worst_inside']:.0f}% of stocks stayed inside their three-month range. Only stocks still listed today are included.")

st.subheader("Do industry trends help?")
q = json.loads((data.DATA / "trend_test.json").read_text())
z = q["10 months->63"]
st.write(f"**Not enough to use.** Tilting forecasts towards industries that did well over the past ten months changed the typical three-month error from {z['error_no_change']:.2f}% to {z['error_with_trend']:.2f}%, tested since 2015. "
         f"In November 2026 the industries that had led during the year tended to lag (rank correlation {q['nov_2026']['year']:+.2f}). So 2026 trends are shown on the Events and drivers page, but do not move the predicted prices.")

st.subheader("Do annual results help?")
a = json.loads((data.DATA / "accounts_test.json").read_text())
st.write("**No, so the app's stored accounts do not move the predicted prices.** Sales growth in a report you add has only a very small effect. Profit, growth, margins, debt, cash flow and valuation were tested on past dates since September 2023, using only results that were already public.")
st.dataframe([{"Forecast length": l, "Error without": a[d]["error_without"], "Error with": a[d]["error_with"], "Dates improved": f"{a[d]['dates_better']} of {a[d]['tests']}"} for d, l in (("63", "3 months"), ("126", "6 months"), ("252", "1 year"))],
             hide_index=True, alt="Forecast error with and without annual results", column_config={c: st.column_config.NumberColumn(format="%.2f%%") for c in ("Error without", "Error with")})
st.caption("Both columns start from the typical stock's actual move, so they show only whether accounts help tell stocks apart. The test periods overlap and cover about three years, and only stocks still listed today are included.")
