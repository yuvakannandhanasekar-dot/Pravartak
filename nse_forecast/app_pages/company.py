import pandas as pd
import streamlit as st
import ui
from core import company as C, data, files, rag, signals, vectors

t = st.session_state.stock
co = data.companies().loc[t]
if not C.has(t):
    st.info("No accounts were found for this company.")
else:
    st.write("  \n".join(C.about(t)).replace("$", "\\$"))
    f = C.table().loc[t]
    if f.odd:
        st.warning("Some of Yahoo's figures for this company contradict each other, so treat these figures with care.")
    m = [(l, s.format(f[k]), h) for l, k, s, h in (
        ("Market value", "market_cap", "₹{:,.0f} crore", "At the 30 October 2026 close."), ("Price to earnings", "pe", "{:.1f}", "Market value divided by net profit over the latest four quarters, or the latest year if a quarter is missing."),
        ("Return on equity", "roe", "{:.1f}%", "Net profit in the latest year as a share of the owners' money in the business."), ("Debt to equity", "debt_to_equity", "{:.2f}", "Total debt divided by the owners' money in the business.")) if pd.notna(f[k]) and not (k == "debt_to_equity" and C.is_bank(t))]
    with st.container(horizontal=True):
        for l, v, h in m: st.metric(l, v, border=True, help=h)
    st.subheader("Results")
    kind = st.segmented_control("Show", ["Quarterly", "Yearly"], default="Quarterly", required=True, key="c_kind", label_visibility="collapsed")
    x = C.frame(t, kind[0])
    if kind == "Quarterly" and files.has(t):
        q = files.quarters(t)[::-1]; ui.bars(q[::-1].rename(columns={"nii_bn": "Net interest income", "net_profit_bn": "Net profit"}), "quarter", ["Net interest income", "Net profit"], "₹%,.0f bn", "Net interest income and net profit by quarter"); n = lambda l: st.column_config.NumberColumn(l, format="%,.0f")
        st.dataframe(q.drop(columns=["known"]), hide_index=True, alt="Quarterly results from the supplied files", column_config={"quarter": "Period", "ended": st.column_config.DateColumn("Ended", format="DD MMM YYYY"), "nii_bn": n("Net interest income"), "net_profit_bn": n("Net profit"),
            "provisions_bn": n("Provisions"), "advances_bn": n("Loans"), "deposits_bn": n("Deposits"), "gross_npa_pct": st.column_config.NumberColumn("Gross bad loans", format="%.2f%%")})
        st.caption("Amounts in ₹ billion, for the bank alone, from the files you supplied.")
    elif len(x):
        n = lambda s: st.column_config.NumberColumn(format=s); top = [c for c in ("Revenue", "Interest income", "Net profit") if c in x]
        ui.bars(x[::-1], "Period", top, "₹%,.0f cr" if C.currency(t) == "INR" else "$%,.0f m", f"{kind} {' and '.join(top).lower()}")
        st.dataframe(x, hide_index=True, alt=f"{kind} results", column_config={c: n("%,.0f") for c in ("Revenue", "Interest income", "Net profit", "Free cash flow", "Total debt")} | {
            "Ended": st.column_config.DateColumn(format="DD MMM YYYY"), "Net margin": n("%.1f%%"), "EPS": st.column_config.NumberColumn("Earnings per share", format="%.2f")})
        st.caption(f"Amounts in {'₹ crore' if C.currency(t) == 'INR' else 'US\\$ million'}, from Yahoo Finance. Only results announced by 30 October 2026 are included." + (" **Yahoo has no newer quarters for this company.**" if kind == "Quarterly" and x.Ended.iloc[0] < pd.Timestamp("2026-06-30") else ""))
    else:
        st.write("No results are available.")

st.subheader("Search this company's records")
if ask := st.text_input("What to look for", key="c_search", placeholder="For example: exports, covid, dividends paid", max_chars=200, help="Searches the business description, accounts, people, price history, events and any reports you added. The assistant uses the same search."):
    if found := rag.everything(ask, t):
        for p in found:
            with st.container(border=True):
                st.markdown(f"**{p['title']}**\n\n" + ("\n".join(f"- {x}" for x in p["text"].splitlines()) if "\n" in p["text"] else p["text"]).replace("$", "\\$"))
                st.caption(f"Source: {p['source']}")
    else:
        st.write(f"Nothing about that was found in the records on {co.Name}.")

st.subheader("Your reports")
if files.has(t):
    seen = {(p["source"], p["date"]) for p in files.passages(t) if p["file"] not in {d["id"] for d in files.documents(t)}}
    st.markdown("\n".join(f"- {s}, {pd.Timestamp(d):%d %b %Y}" for s, d in sorted(seen, key=lambda v: v[1], reverse=True)))
said = {r["id"]: r for r in signals.reports(t)}
for d in files.documents(t):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{d['title']}**, {pd.Timestamp(d['date']):%d %b %Y}: {d['pages']:,} pages, {d['passages']:,} passages")
        if d["id"] in said and (said[d["id"]]["target"] or said[d["id"]]["sales"] or not said[d["id"]]["on"]):
            on = st.toggle("Use in the forecast", value=said[d["id"]]["on"], key=f"use_{d['id']}")
            if on != said[d["id"]]["on"]: files.use_in_forecast(t, d["id"], on); st.rerun()
        if st.button("Remove", key=f"rm_{d['id']}", icon=":material/delete:", type="tertiary"):
            files.remove(t, d["id"]); vectors.ready(t); st.rerun()
    if r := said.get(d["id"]):
        used = ([f"a target price of {ui.rs(r['target']['price'])} (page {r['target']['page']})"] if r["target"] else []) + ([f"sales growth of {100 * r['sales']['growth']:+.1f}% to {pd.Timestamp(r['sales']['ended']):%d %b %Y} (page {r['sales']['page']})"] if r["sales"] else [])
        st.caption(("Switched off, so it does not change the forecast." if not r["on"] else (f"In the forecast: {' and '.join(used)}. " if used else "Not in the forecast. ") + " ".join(r["notes"])).replace("$", "\\$"))
if t in vectors.BUSY:
    st.caption(f"Adding to the vector database: {vectors.BUSY[t][0]:,} of {vectors.BUSY[t][1]:,} passages done. You can already ask about these reports, by keyword.")
if msg := st.session_state.pop("c_msg", None):
    (st.success if msg[0] else st.warning)(msg[1])
with st.form("c_add", clear_on_submit=True):
    up = st.file_uploader(f"Add a PDF about {co.Name} or any other company", type="pdf", max_upload_size=files.MAX_MB, help=f"For example a results filing, annual report or broker report, up to {files.MAX_PAGES:,} pages. It stays on this computer.")
    auto = st.checkbox("File it under the company named in the report", value=True, help=f"The app reads the company's name from the first pages and the file name. A report on ICICI Bank goes to ICICI Bank, whichever stock is open. Untick to keep it under {co.Name}.")
    a, b = st.columns(2)
    title = a.text_input("Name", placeholder="For example: Q2 FY27 results filing", max_chars=80)
    when = b.date_input("Date of the report", None, min_value="2000-01-01", max_value=data.CUTOFF.date(), format="DD/MM/YYYY", help="Up to 30 October 2026, so that nothing later reaches the assistant.")
    if st.form_submit_button("Add report", type="primary"):
        if up is None or when is None:
            st.error("Choose a PDF and enter its date.")
        else:
            try:
                with st.spinner("Reading the PDF. A very long one can take a minute or two."):
                    r = files.add(t, up.getvalue(), title or up.name.rsplit(".", 1)[0], when, up.name if auto else None); to = r["ticker"]; nm = data.companies().Name[to]; vectors.ready(to)
                where = "" if to == t and not r.get("about") else f" It is filed under **{nm}**, because it is about {r['header_name']}" + (", which is not listed itself." if r.get("about") else ".")
                st.session_state.c_msg = (True, f"Added {r['title']}: {r['pages']:,} pages." + (f" {r['blank']:,} of them have no readable text, so the assistant cannot see those. They may be pictures." if r["blank"] > .05 * r["pages"] else "") + where + f" You can now ask the assistant about {nm}.") if r["names_company"] else (False, f"Added {r['title']}, but it does not name {co.Name}, and no other listed company could be read from its first pages. Remove it if it belongs to another company.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
st.caption("Ask the assistant about a report's contents, a page (\"what does page 812 say\") or a summary. A broker's target price or yearly sales growth found in a report also changes the forecast a little. The Forecast page shows by how much.")
