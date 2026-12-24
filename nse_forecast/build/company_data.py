"""Downloads every company's accounts and profile from Yahoo Finance. Safe to stop and run again: finished companies are skipped.

    python -m build.company_data          download into data/raw/company.jsonl, then write data/accounts.parquet and data/profiles.parquet
    python -m build.company_data pack     only write the two tables from what has been downloaded"""
import json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import yfinance as yf
from core import company, data

RAW = data.DATA / "raw" / "company.jsonl"
INCOME = ["Total Revenue", "Operating Revenue", "Net Interest Income", "Interest Income", "Interest Expense", "EBITDA", "EBIT", "Operating Income", "Pretax Income", "Tax Provision", "Net Income", "Net Income Common Stockholders", "Diluted EPS", "Basic EPS", "Diluted Average Shares", "Reconciled Depreciation"]
BALANCE = ["Total Assets", "Total Liabilities Net Minority Interest", "Stockholders Equity", "Total Debt", "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "Current Assets", "Current Liabilities", "Inventory", "Accounts Receivable", "Ordinary Shares Number", "Net PPE"]
CASH = ["Operating Cash Flow", "Capital Expenditure", "Free Cash Flow", "Cash Dividends Paid"]
PROFILE = ["longBusinessSummary", "sector", "industry", "fullTimeEmployees", "city", "state", "website", "heldPercentInsiders", "heldPercentInstitutions", "financialCurrency"]
CHECK = ["marketCap", "sharesOutstanding", "currentPrice", "trailingPE", "bookValue"]      # only to test our own figures; later than the cut-off, so never shown
lock = threading.Lock(); stop = threading.Event()


def patient(f):
    """Yahoo asks for a pause now and then; wait and try again rather than record an empty company."""
    for wait in (0, 20, 60, 120):
        time.sleep(wait)
        try:
            return f()
        except yf.exceptions.YFRateLimitError:
            continue
        except Exception:
            return None
    stop.set(); raise RuntimeError("Yahoo Finance is still refusing requests. Run this again later; it will carry on from here.")


def one(t: str) -> None:
    if stop.is_set():
        return
    y = yf.Ticker(t); rows = []
    for name, freq, items in (("quarterly_income_stmt", "Q", INCOME), ("income_stmt", "Y", INCOME), ("quarterly_balance_sheet", "Q", BALANCE), ("balance_sheet", "Y", BALANCE), ("cashflow", "Y", CASH)):
        d = patient(lambda: getattr(y, name))
        if d is None or d.empty: continue
        for item in items:
            if item in d.index:
                rows += [[freq, str(c)[:10], item, float(v)] for c, v in d.loc[item].items() if pd.notna(v)]
    info = patient(lambda: y.info) or {}; when = []
    if data.companies().Turnover_cr.rank(ascending=False)[t] <= 1500:      # small companies have no announcement dates there
        e = patient(lambda: y.earnings_dates); when = [] if e is None else sorted({str(x)[:10] for x in e.index})
    out = {"t": t, "rows": rows, "profile": {k: info.get(k) for k in PROFILE} | {"officers": [[o.get("name"), o.get("title")] for o in info.get("companyOfficers") or []][:8]}, "announced": when, "check": {k: info.get(k) for k in CHECK}, "got": str(pd.Timestamp.now().date())}
    with lock, RAW.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")


def pack() -> None:
    R = {x["t"]: x for x in map(json.loads, RAW.open(encoding="utf-8"))}; acc, prof = [], []
    for t, x in R.items():
        said = [pd.Timestamp(d) for d in x["announced"]]
        for freq, end, item, v in x["rows"]:
            e = pd.Timestamp(end); a = next((d for d in said if e < d <= e + pd.Timedelta(days=100)), pd.NaT)
            # Without a date, assume the legal deadline: 45 days after a quarter, 60 after the year end in March
            known = a if pd.notna(a) else e + pd.Timedelta(days=60 if e.month == 3 else 45)
            if known <= data.CUTOFF: acc.append((t, freq, e, item, v, a))
        p = x["profile"]; prof.append({"Ticker": t, "got": x["got"], **{k: p.get(k) for k in PROFILE}, "officers": json.dumps(p["officers"], ensure_ascii=False)})
    A = pd.DataFrame(acc, columns=["Ticker", "freq", "end", "item", "value", "announced"]).drop_duplicates(["Ticker", "freq", "end", "item"]).sort_values(["Ticker", "freq", "item", "end"])
    A.to_parquet(data.DATA / "accounts.parquet", index=False, row_group_size=20000); P = pd.DataFrame(prof); P["fullTimeEmployees"] = pd.to_numeric(P.fullTimeEmployees, errors="coerce")
    for c in ("heldPercentInsiders", "heldPercentInstitutions"): P[c] = pd.to_numeric(P[c], errors="coerce")
    P.sort_values("Ticker").to_parquet(data.DATA / "profiles.parquet", index=False)
    company.profiles.cache_clear(); print("rupee accounts labelled as dollars:", company.fix_currency()); company.build_table()
    print(f"{len(R)} companies, {A.Ticker.nunique()} with accounts, {P.longBusinessSummary.notna().sum()} with a description, {len(A):,} figures")


if __name__ == "__main__":
    if sys.argv[1:] != ["pack"]:
        done = {json.loads(l)["t"] for l in RAW.open(encoding="utf-8")} if RAW.exists() else set()
        todo = [t for t in data.companies().sort_values("Turnover_cr", ascending=False).index if t not in done]; print(len(done), "done,", len(todo), "to go", flush=True)
        with ThreadPoolExecutor(6) as p:
            for i, _ in enumerate(p.map(one, todo), 1):
                if i % 100 == 0: print(i, time.strftime("%H:%M:%S"), flush=True)
    pack()
