"""Do yearly accounts improve the forecasts? A walk-forward test, using only figures that were public on each past date.

Every three months from June 2023, stocks are ranked on their latest yearly results. A ridge regression fitted only on outcomes already known
by then predicts how each stock will do against the typical stock. Its effect on the error of the predicted price is then measured.

Run: python -m build.accounts_test       (writes data/accounts_test.json)"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from core import company, data

F = ["earnings_yield", "book_yield", "cash_yield", "roe", "margin", "profit_growth", "revenue_growth", "debt_to_equity"]


def features() -> pd.DataFrame:
    a = pd.read_parquet(data.DATA / "accounts.parquet"); a = a[a.freq == "Y"].pivot(index=["Ticker", "end"], columns="item", values="value").sort_index()
    p, r, e = a["Net Income"], a["Total Revenue"].fillna(a["Interest Income"]), a["Stockholders Equity"].where(lambda v: v > 0); g = lambda s: s.groupby(level=0).shift(1)
    x = pd.DataFrame({"profit": p, "equity": e, "fcf": a["Free Cash Flow"], "roe": p / e, "margin": (p / r.where(r > 0)).clip(-1, 1), "profit_growth": ((p - g(p)) / g(p).abs()).clip(-3, 3), "revenue_growth": (r / g(r).where(lambda v: v > 0) - 1).clip(-1, 3), "debt_to_equity": a["Total Debt"] / e}).reset_index()
    x["known"] = x.end + pd.to_timedelta(np.where(x.end.dt.month == 3, 60, 75), "D"); return x[x.known <= data.CUTOFF]


def main():
    X = features(); T = company.table(); T = T[(T.turnover >= 1) & ~T.odd & T.market_cap.notna()]
    P = pd.read_parquet(data.DATA / "prices.parquet", columns=["Ticker", "Date", "Close"]); P = P[(P.Date >= "2023-01-01") & (P.Date <= data.CUTOFF) & P.Ticker.isin(T.index) & (P.Close > 0)]
    C = P.pivot(index="Date", columns="Ticker", values="Close").sort_index().ffill(limit=5); days = C.index; out = {}
    for h in (63, 126, 252):
        rows = []
        for o in pd.date_range("2023-06-30", data.CUTOFF, freq="QE"):
            i = days.searchsorted(o, "right") - 1
            if i + h >= len(days): break
            k = X[X.known <= days[i]].sort_values("end").groupby("Ticker").tail(1).set_index("Ticker"); s, y = C.iloc[i], np.log(C.iloc[i + h] / C.iloc[i])
            d = k.join(pd.DataFrame({"s": s, "y": y}), how="inner").dropna(subset=["s", "y", "profit"]); cap = T.market_cap.reindex(d.index) * d.s / data.companies().Close.reindex(d.index) * 1e7
            fx = np.where([company.currency(t) == "USD" for t in d.index], 85, 1); d["earnings_yield"], d["book_yield"], d["cash_yield"] = d.profit * fx / cap, d.equity * fx / cap, d.fcf * fx / cap
            z = d[F].rank(pct=True).sub(.5).fillna(0); z["y"], z["i"], z["o"] = d.y - d.y.median(), i, str(days[i].date()); rows.append(z)
        A = pd.concat(rows); res = []
        for i in sorted(A.i.unique()):
            tr, te = A[A.i + h <= i], A[A.i == i]
            if not len(tr): continue
            M = tr[F].to_numpy(); w = np.linalg.solve(M.T @ M + .1 * len(M) * np.eye(len(F)) / 12, M.T @ tr.y.clip(-1, 1)); f = te[F].to_numpy() @ w
            err = lambda m: 100 * np.abs(np.exp(m - te.y) - 1).mean()      # % error of a price forecast that starts from the typical stock's move
            res.append({"date": te.o.iloc[0], "stocks": len(te), "rank_correlation": float(spearmanr(f, te.y)[0]), "error_without": err(0), "error_with": err(f), "error_quarter": err(f / 4), **{f"only_{c}": float(spearmanr(te[c], te.y)[0]) for c in F}})
        R = pd.DataFrame(res); d = R.error_with - R.error_without; n = max(1, len(R) * 63 / h)      # overlapping windows are not separate evidence
        out[h] = {"tests": len(R), "separate_periods": round(n, 1), "rank_correlation": R.rank_correlation.mean(), "dates_positive": int((R.rank_correlation > 0).sum()), "error_without": R.error_without.mean(), "error_with": R.error_with.mean(), "error_with_quarter_strength": R.error_quarter.mean(), "quarter_dates_better": int((R.error_quarter < R.error_without).sum()), "change": d.mean(), "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(n))) if len(R) > 2 else None, "dates_better": int((d < 0).sum())}
        print(h, {k: round(v, 3) if v is not None else None for k, v in out[h].items()}); print(R.round(3).iloc[:, :5].to_string()); print(R[[c for c in R if c.startswith("only_")]].mean().round(3).to_dict())
    (data.DATA / "accounts_test.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
