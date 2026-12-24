"""2026 trend table for every stock, a check of the trend report's claims, and a test of whether industry trends help forecasts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from core.models import clean_close

D = Path(__file__).resolve().parents[1] / "data"
END = pd.Timestamp("2026-10-30")


def main():
    c = pd.read_parquet(D / "companies.parquet").set_index("Ticker")
    m = pd.read_parquet(D / "macro.parquet")["Nifty 50"].dropna()
    p = pd.read_parquet(D / "prices.parquet", columns=["Ticker", "Date", "Close"], filters=[("Date", ">=", pd.Timestamp("2015-01-01"))])
    w = p.pivot(index="Date", columns="Ticker", values="Close").loc[:END]
    rows = []
    for t in w.columns[w.loc["2026-01-01":].notna().sum() > 1]:
        s = clean_close(w[t].loc["2025-12-01":].dropna()).loc["2026-01-01":]
        sep = s.loc[:"2026-09-30"]
        if len(s) < 2:
            continue
        r = np.log(s).diff()
        rows.append({"Ticker": t, "from": s.index[0], "start": s.iloc[0], "close": s.iloc[-1], "year": 100 * (s.iloc[-1] / s.iloc[0] - 1),
                     "vs_nifty": 100 * (s.iloc[-1] / s.iloc[0] - m[:END].iloc[-1] / m[:s.index[0]].iloc[-1]),
                     "october": 100 * (s.iloc[-1] / sep.iloc[-1] - 1) if len(sep) else np.nan, "volatility": 100 * r.std() * 252**.5,
                     "worst_fall": 100 * (s / s.cummax() - 1).min()})
    T = pd.DataFrame(rows)
    nifty_oct = 100 * (m[:END].iloc[-1] / m[:"2026-09-30"].iloc[-1] - 1)
    T["october_vs_nifty"] = T.october - nifty_oct
    T.to_parquet(D / "trends_2026.parquet", index=False)

    R = pd.read_csv(D / "report_2026.csv").assign(Ticker=lambda d: d.symbol + ".NS").merge(T, on="Ticker", how="left")
    x = np.where(R.period == "oct", R.october_vs_nifty, R.vs_nifty)
    R["measured"] = x
    R["agrees"] = np.where(R.claim == "none", "No direction claimed", np.where(np.isnan(x), "No price data", np.where((x > 0) == (R.claim == "up"), "Yes", "No")))
    R[["Ticker", "claim", "period", "reason", "measured", "agrees"]].to_parquet(D / "report_check.parquet", index=False)

    # do past industry trends (relative to the market) say anything about the next month or quarter?
    # Uses each stock's real period return. (Adding up daily industry medians gives a false, much stronger link.)
    ind = c.Industry.dropna(); w5 = w[[t for t in ind.index if t in w]].ffill(limit=5); L = np.log(w5)
    grp = lambda a, b: L.iloc[b].sub(L.iloc[a]).where(lambda r: r.abs() < 1.5).groupby(ind).median()
    out = {}
    for name, back in (("10 months", 207), ("1 month", 21)):
        for fwd in (21, 63):
            ic, err0, err1, hist = [], [], [], []
            for i in range(back, len(L) - fwd, fwd):
                past, nxt = grp(i - back, i), L.iloc[i + fwd].sub(L.iloc[i])
                n = nxt.where(nxt.abs() < 1.5); gi = n.groupby(ind).median()
                x, y = past - past.mean(), gi - gi.mean()
                ic.append(x.corr(y, method="spearman"))
                if len(hist) >= 8:   # slope learned only from earlier periods
                    hx, hy = (pd.concat(z) for z in zip(*hist)); k = (hx * hy).sum() / (hx ** 2).sum()
                    tilt = ind.map(k * x).reindex(n.index)
                    err0.append(n.abs().median()); err1.append((n - tilt).abs().median())
                hist.append((x, y))
            out[f"{name}->{fwd}"] = {"rank_corr": round(float(np.mean(ic)), 3), "t": round(float(np.mean(ic) / np.std(ic, ddof=1) * len(ic)**.5), 2), "periods": len(ic),
                                     "error_no_change": round(100 * float(np.mean(err0)), 2), "error_with_trend": round(100 * float(np.mean(err1)), 2)}
    H = pd.read_parquet(D / "holdout.parquet"); f = 100 * (H.iloc[21] / H.iloc[0] - 1)
    q = pd.DataFrame({"next": f, "year": T.set_index("Ticker").vs_nifty, "oct": T.set_index("Ticker").october}).join(ind).dropna().groupby("Industry").median()
    out["nov_2026"] = {"year": round(float(q.year.corr(q.next, method="spearman")), 2), "oct": round(float(q.oct.corr(q.next, method="spearman")), 2), "industries": len(q)}
    out["nifty"] = {"year": round(100 * (m[:END].iloc[-1] / m["2026-01-01":].iloc[0] - 1), 2), "october": round(nifty_oct, 2)}
    (D / "trend_test.json").write_text(json.dumps(out, indent=1))
    return T, R, out


if __name__ == "__main__":
    T, R, out = main()
    print(len(T)); print(json.dumps(out)); print(R[["Ticker", "claim", "period", "year", "october", "measured", "agrees"]].round(1).to_string()); print(R.agrees.value_counts())
