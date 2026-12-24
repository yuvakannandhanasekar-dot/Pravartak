import streamlit as st
import ui

st.set_page_config(layout="wide")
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
st.title(page.title)
page.run()
st.caption("Statistical estimates for learning, not investment advice. Prices: Yahoo Finance; models learned from data up to 30 October 2026.")
