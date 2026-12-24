"""Combine data/raw into data/prices.parquet (sorted by ticker, fast to filter), macro.parquet and companies.parquet."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from build.download import MACRO
RAW, D = ROOT / "data/raw", ROOT / "data"
a = pd.concat([pd.read_parquet(f) for f in RAW.glob("part*.parquet")], ignore_index=True)
a["Date"] = pd.to_datetime(a["Date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ms]")
a = a[a.Date <= "2026-10-31"].drop_duplicates(["Ticker", "Date"]).sort_values(["Ticker", "Date"])
m = a[a.Ticker.isin(MACRO)]
m.pivot(index="Date", columns="Ticker", values="Close").rename(columns=MACRO).to_parquet(D / "macro.parquet")
a = a[~a.Ticker.isin(MACRO)]
for c in ["Open", "High", "Low", "Close", "Adj Close", "Dividends", "Stock Splits"]:
    a[c] = a[c].astype("float32")
a.to_parquet(D / "prices.parquet", index=False, row_group_size=60_000, compression="zstd")
e = pd.read_csv(RAW / "equity_l.csv"); e.columns = e.columns.str.strip()
n = pd.read_csv(RAW / "nifty500.csv").set_index("Symbol")
e["Ticker"] = e.SYMBOL.str.strip() + ".NS"
g = a.groupby("Ticker")
s = pd.DataFrame({"First": g.Date.min(), "Last": g.Date.max(), "Days": g.size(), "Close": g.Close.last()})
t = a[a.Date >= "2026-08-01"].assign(tv=lambda x: x.Close * x.Volume).groupby("Ticker").tv.median() / 1e7
s["Turnover_cr"] = t
s = s.join(e.set_index("Ticker")[["NAME OF COMPANY", "SERIES", "DATE OF LISTING"]].rename(columns={"NAME OF COMPANY": "Name", "SERIES": "Series", "DATE OF LISTING": "Listed"}))
s["Industry"] = [n.Industry.get(x[:-3], None) for x in s.index]
s["Nifty500"] = [x[:-3] in n.index for x in s.index]
s.Name = s.Name.fillna(s.index.to_series().str[:-3])
s.reset_index().to_parquet(D / "companies.parquet", index=False)
print(len(a), len(s), "stale before Oct 30:", (s.Last < "2026-10-30").sum(), "under 120 days:", (s.Days < 121).sum(), "not in list:", s.Series.isna().sum())
print(pd.read_parquet(D / "macro.parquet").agg(["first_valid_index", "last_valid_index"]).T)
