"""Loading and shared lookups. Everything here stops at 30 October 2026 except `live_*` and `holdout`."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
CUTOFF = pd.Timestamp("2026-10-30")


@lru_cache(1)
def companies() -> pd.DataFrame:
    return pd.read_parquet(DATA / "companies.parquet").set_index("Ticker").sort_index()


@lru_cache(64)
def history(ticker: str) -> pd.DataFrame:
    d = pd.read_parquet(DATA / "prices.parquet", filters=[("Ticker", "==", ticker)])
    d = d.drop(columns="Ticker").set_index("Date").sort_index()
    d.index = d.index.astype("datetime64[ns]")
    return d


@lru_cache(1)
def macro() -> pd.DataFrame:
    m = pd.read_parquet(DATA / "macro.parquet")
    m.index = m.index.astype("datetime64[ns]")
    return m


@lru_cache(64)
def market_mu(asof: pd.Timestamp = CUTOFF) -> float:
    """The market's log growth per year over the ten years before `asof` (Sensex, which goes back furthest)."""
    s = macro()["Sensex"].dropna()
    s = s[(s.index <= asof) & (s.index > asof - pd.DateOffset(years=10))]
    return float(np.log(s.iloc[-1] / s.iloc[0]) / ((s.index[-1] - s.index[0]).days / 365.25))


def table(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")
