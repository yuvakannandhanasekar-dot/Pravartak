from pathlib import Path
import streamlit as st
import look, ui

A = Path(__file__).parent / "assets"
st.set_page_config(layout="wide", page_icon=str(A / "mark.svg"))
st.logo(str(A / "logo.svg"), icon_image=str(A / "mark.svg"), size="large")
P = lambda f, t, i, h: st.Page(f"app_pages/{f}.py", title=t, icon=f":material/{i}:", help=h)
page = st.navigation([
    P("forecast", "Forecast", "show_chart", "Predicted closing price of one stock on any future date, from eight models."),
    P("planner", "Profit planner", "calculate", "Net profit or loss for a purchase, and the models' best days to buy and sell."),
    P("events", "Events and drivers", "bolt", "What past problems did to the stock, live headlines, and links to oil, rupee and other factors."),
    P("company", "Company files", "folder_open", "A company's accounts, valuation and people, and the reports you add for the assistant."),
    P("screener", "All stocks", "table_rows", "Forecast ranges for every modelled NSE stock. Filter, sort and download."),
    P("accuracy", "Accuracy", "fact_check", "How the models did against real prices, including Nov-Dec 2026."),
    P("diary", "Diary", "menu_book", "Forecasts saved before their date, then scored against real prices."),
    P("assistant", "Assistant", "chat", "Ask about a stock, its forecast or its past problems."),
])
ui.sidebar()
look.header(page.title)
page.run()
st.caption("Statistical estimates for learning, not investment advice. Prices: Yahoo Finance; models learned from data up to 30 October 2026.")
