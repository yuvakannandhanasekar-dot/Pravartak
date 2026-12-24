"""Closing prices after the cutoff. Used only to score forecasts, never to make them."""
import sys, logging
from pathlib import Path
import pandas as pd, yfinance as yf
ROOT = Path(__file__).resolve().parents[1]
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
k, n = int(sys.argv[1]), int(sys.argv[2])
yf.set_tz_cache_location(str(ROOT / f"data/raw/tz{k}"))
c = pd.read_parquet(ROOT / "data/companies.parquet"); ts = sorted(c[c.Days >= 121].Ticker)[k::n]
out = []
for i in range(0, len(ts), 60):
    d = yf.download(ts[i:i+60], start="2026-10-30", end="2026-12-23", auto_adjust=False, threads=4, progress=False)["Close"]
    out.append(d)
d = pd.concat(out, axis=1); d.index = pd.to_datetime(d.index).tz_localize(None)
d.to_parquet(ROOT / f"data/raw/holdout{k}.parquet"); print(k, d.shape, int(d.iloc[-1].isna().sum()))
