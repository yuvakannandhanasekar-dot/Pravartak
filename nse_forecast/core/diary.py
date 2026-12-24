"""The forecast diary: forecasts written down before their date arrives, then scored once against the real price.

Two sets are kept apart. `start` is one batch covering every modelled stock, locked once and never rewritten. `mine` holds the forecasts
viewed on the Forecast page. Prices fetched here are used only for scoring. They never reach the models."""
from __future__ import annotations
import json, threading
from pathlib import Path
import numpy as np
import pandas as pd
from core import data
from core.calendar import future_days

DIR, START = data.DATA / "diary", data.DATA / "diary_start.parquet"
COLS = ["ticker", "made", "start", "s0", "target", "low", "mid", "high", "p_up", "files"]
KEY = ["ticker", "start", "target", "files"]
LOCK = threading.Lock()


def now() -> pd.Timestamp:
    return pd.Timestamp.now("Asia/Kolkata").tz_localize(None)


def _read(name: str, cols: list[str]) -> pd.DataFrame:
    f = Path(DIR) / name; rows = []
    for x in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        try: rows.append(json.loads(x))
        except ValueError: pass      # a line cut short by a crash
    d = pd.DataFrame(rows, columns=cols)
    for c in ("made", "start", "target", "price_date"):
        if c in d: d[c] = pd.to_datetime(d[c]).astype("datetime64[ns]")
    return d


def _append(name: str, rows: list[dict]) -> None:
    Path(DIR).mkdir(parents=True, exist_ok=True)
    with (Path(DIR) / name).open("a", encoding="utf-8") as f:
        f.write("".join("\n" * (i == 0 and f.tell() > 0) + json.dumps(r) + "\n" for i, r in enumerate(rows)))


def save(ticker: str, start, s0: float, target, low: float, mid: float, high: float, p_up: float, files: bool = False, at=None) -> bool:
    """Writes one forecast down. False if its date is not in the future or it is already there: the first version stands."""
    at, start, target = pd.Timestamp(at) if at is not None else now(), pd.Timestamp(start).normalize(), pd.Timestamp(target).normalize()
    if target <= at.normalize() or not all(np.isfinite([s0, low, mid, high])):
        return False
    with LOCK:
        d = _read("mine.jsonl", COLS)
        if len(d) and ((d.ticker == ticker) & (d.start == start) & (d.target == target) & (d.files == files)).any():
            return False
        _append("mine.jsonl", [{"ticker": ticker, "made": str(at.floor("s")), "start": str(start.date()), "s0": float(s0), "target": str(target.date()), "low": float(low), "mid": float(mid), "high": float(high), "p_up": float(p_up), "files": bool(files)}])
    return True


def lock_start(at=None) -> pd.DataFrame:
    """Locks the 30 October forecasts of every stock whose dates are still ahead. Refuses to replace a batch that exists."""
    if Path(START).exists(): raise FileExistsError("The starting batch is already locked.")
    at = pd.Timestamp(at) if at is not None else now(); s = data.table("signals"); s = s[s.model == "Average of all"]
    ahead = future_days(data.CUTOFF, data.CUTOFF + pd.DateOffset(years=2)); s = s.assign(target=ahead[s.days.to_numpy() - 1].astype("datetime64[ns]"), start=data.CUTOFF, made=at.floor("s"), files=False)
    d = s[s.target > at.normalize()].rename(columns={"Ticker": "ticker", "p10": "low", "median": "mid", "p90": "high"})[COLS].reset_index(drop=True); d.to_parquet(START, index=False); return d


def entries() -> pd.DataFrame:
    """Every forecast in the diary, with its real price once scored. `set` is "start" or "mine"."""
    a = pd.read_parquet(START) if Path(START).exists() else pd.DataFrame(columns=COLS); m = _read("mine.jsonl", COLS).drop_duplicates(KEY)
    parts = [x.assign(set=n) for n, x in (("start", a), ("mine", m)) if len(x)]
    if not parts: return pd.DataFrame(columns=[*COLS, "set", "actual", "price_date", "status"])
    r = _read("scores.jsonl", ["ticker", "start", "target", "actual", "price_date"]).drop_duplicates(["ticker", "start", "target"])
    d = pd.concat(parts, ignore_index=True).merge(r.assign(done=True), on=["ticker", "start", "target"], how="left")
    d["status"] = np.where(d.done.isna(), "waiting", np.where(d.actual.isna(), "no price", "scored")); return d.drop(columns="done")


def due(d: pd.DataFrame, at=None) -> pd.DataFrame:
    """Forecasts whose day has closed and that have no score yet. Closing prices are taken as final from 6 pm."""
    at = pd.Timestamp(at) if at is not None else now(); last = at.normalize() - pd.Timedelta(days=int(at.hour < 18))
    return d[(d.status == "waiting") & (d.target <= last)]


def fetch(tickers: list[str], start) -> dict[str, pd.DataFrame]:
    """Daily closes and splits from Yahoo Finance since `start`."""
    import yfinance as yf
    x = yf.download(tickers, start=str(pd.Timestamp(start).date()), auto_adjust=False, actions=True, group_by="ticker", threads=4, progress=False); x.index = pd.to_datetime(x.index).tz_localize(None).normalize()
    return {t: x[t][["Close", "Stock Splits"]] for t in tickers if t in x.columns.get_level_values(0)}


def real_price(p: pd.DataFrame, s0: float, start, target, at) -> tuple[float | None, pd.Timestamp | None] | None:
    """(close on the target day, its date), in the same shares as the saved starting price. None means wait; (None, None) means no price ever came.
    Yahoo restates old closes after a split. Comparing the saved start with today's figure for that day shows which splits it did not include yet."""
    c = p.Close.dropna(); start, target, late = pd.Timestamp(start), pd.Timestamp(target), (pd.Timestamp(at).normalize() - pd.Timestamp(target)).days
    if not (c.index >= target).any() and late < 5:
        return None      # the price may simply not be published yet
    c = c[(c.index <= target) & (c.index > start) & (c.index >= target - pd.Timedelta(days=7))]      # the last close before, if the target was a holiday
    if not len(c):
        return (None, None) if late > 30 else None
    k = p["Stock Splits"].fillna(0); k = k[(k.index > start) & (k > 0)]; then = p.Close.dropna().loc[:start]; f = 1.
    if len(k) and len(then):
        f = min([1., *k[::-1].cumprod()], key=lambda f: abs(np.log(s0 / then.iloc[-1] / f)))
    return float(c.iloc[-1] * f), c.index[-1]


def score(at=None, get=None, on_step=lambda share: None) -> dict:
    """Looks up the real price of every forecast that is due and writes it down once."""
    at = pd.Timestamp(at) if at is not None else now(); d = due(entries(), at).drop_duplicates(["ticker", "start", "target"]); T = sorted(d.ticker.unique()); n = {"scored": 0, "no_price": 0, "waiting": 0}
    for i in range(0, len(T), 50):
        g = d[d.ticker.isin(T[i:i + 50])]; P = (get or fetch)(T[i:i + 50], g.start.min() - pd.Timedelta(days=7)); rows = []
        if not any(len(p.Close.dropna()) for p in P.values()): raise ConnectionError("No prices could be fetched.")      # an outage must not be read as missing prices
        for r in g.itertuples():
            x = real_price(P[r.ticker], r.s0, r.start, r.target, at) if r.ticker in P else None
            if x is None: n["waiting"] += 1; continue
            rows.append({"ticker": r.ticker, "start": str(r.start.date()), "target": str(r.target.date()), "actual": x[0], "price_date": str(x[1].date()) if x[1] is not None else None}); n["scored" if x[0] is not None else "no_price"] += 1
        if rows:
            with LOCK: _append("scores.jsonl", rows)
        on_step(min(1., (i + 50) / len(T)))
    return n


LENGTHS = [(0, 45, "Up to 6 weeks"), (45, 135, "About 3 months"), (135, 270, "About 6 months"), (270, 800, "About 1 year or more")]


def results(d: pd.DataFrame) -> pd.DataFrame:
    """Scores by set and length: typical error against no change, and how often the real price was inside the range."""
    x = d[d.status == "scored"].copy(); rows = []
    if not len(x): return pd.DataFrame()
    x["err"], x["none"], x["inside"], x["n"] = 100 * (x.mid / x.actual - 1).abs(), 100 * (x.s0 / x.actual - 1).abs(), 100. * x.actual.between(x.low, x.high), (x.target - x.start).dt.days
    for s in ("start", "mine"):
        for a, b, l in LENGTHS:
            g = x[(x.set == s) & (x.n >= a) & (x.n < b)]
            if len(g): rows.append({"set": s, "length": l, "forecasts": len(g), "dates": g.target.nunique(), "error": g.err.median(), "no_change": g.none.median(), "inside": g.inside.mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = lock_start(); print(len(d), "forecasts locked for", d.ticker.nunique(), "stocks:", d.groupby("target").size().to_dict())
