"""Join the parts written by forecast_all.py and holdout.py into the two files the app reads."""
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data"
if __name__ == "__main__":
    s = sorted((D / "raw").glob("signals*.parquet"))
    h = sorted((D / "raw").glob("holdout*.parquet"))
    if s:
        pd.concat([pd.read_parquet(f) for f in s], ignore_index=True).to_parquet(D / "signals.parquet", index=False)
    if h:
        # 21 Dec 2026 is the last day with prices for nearly every stock
        pd.concat([pd.read_parquet(f) for f in h], axis=1).sort_index().loc[:"2026-12-21"].to_parquet(D / "holdout.parquet")
    print(len(s), "forecast parts and", len(h), "price parts joined")
