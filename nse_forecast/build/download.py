"""Download daily history for every NSE-listed equity, up to 31 October 2026.

Run all parts (in parallel if you like), then build/assemble.py:
    python build/download.py 0 4   ...   python build/download.py 3 4
Finished batches are kept in data/raw, so a rerun only fetches what is missing.
"""
import io, logging, sys, time, urllib.request
from pathlib import Path
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
END = "2026-11-01"  # exclusive
LIST_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
MACRO = {"^NSEI": "Nifty 50", "^BSESN": "Sensex", "^INDIAVIX": "India VIX", "INR=X": "USD/INR",
         "BZ=F": "Brent crude", "GC=F": "Gold", "^TNX": "US 10-year yield", "^GSPC": "S&P 500",
         "^NSEBANK": "Nifty Bank", "^CNXIT": "Nifty IT"}


def symbols() -> list[str]:
    f = RAW / "equity_l.csv"
    if not f.exists():
        req = urllib.request.Request(LIST_URL, headers={"User-Agent": "Mozilla/5.0"})
        f.write_bytes(urllib.request.urlopen(req, timeout=40).read())
    d = pd.read_csv(f)
    return sorted(d["SYMBOL"].str.strip() + ".NS")


def fetch(tickers, threads=4):
    d = yf.download(tickers, start="1990-01-01", end=END, auto_adjust=False, actions=True,
                    group_by="ticker", threads=threads, progress=False)
    out = []
    for t in tickers:
        if t in d.columns.get_level_values(0):
            x = d[t].dropna(subset=["Close"])
            if len(x):
                x = x.reset_index()
                x.insert(0, "Ticker", t)
                out.append(x)
    return out


def main(k, n):
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"tz{k}").mkdir(exist_ok=True)
    yf.set_tz_cache_location(str(RAW / f"tz{k}"))
    done = {t for f in RAW.glob("part*.parquet") for t in pd.read_parquet(f, columns=["Ticker"])["Ticker"].unique()}
    todo = [t for t in symbols() + list(MACRO) if t not in done][k::n]
    missing = []
    for i in range(0, len(todo), 40):
        b = todo[i:i + 40]
        got = fetch(b)
        left = [t for t in b if t not in {g.Ticker.iloc[0] for g in got}]
        if left:
            time.sleep(1)
            got += fetch(left, 2)
        missing += [t for t in b if t not in {g.Ticker.iloc[0] for g in got}]
        if got:
            a = pd.concat(got)
            a.columns.name = None
            a.to_parquet(RAW / f"part{k}_{int(time.time()*1000)}.parquet", index=False)
        print(k, i + len(b), "/", len(todo), "missing", len(missing), flush=True)
    print(k, "DONE missing", missing, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
