"""Finds dates when the market was closed but Yahoo Finance repeated old prices -> data/closed_days.csv"""
import pandas as pd
from core.data import DATA

if __name__ == "__main__":
    d = pd.read_parquet(DATA / "prices.parquet", columns=["Ticker", "Date", "High", "Low", "Volume"])
    still = ((d.Volume == 0) & (d.High == d.Low)).groupby(d.Date).mean()
    out = still[still > .8].index
    pd.DataFrame({"Date": out}).to_csv(DATA / "closed_days.csv", index=False, date_format="%Y-%m-%d"); print(len(out), "dates")
