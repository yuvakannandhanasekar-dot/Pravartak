"""How much does reported sales growth say about later returns? Measures the link that added reports use, on figures that were public on each past date.

On each quarter-end, stocks are compared with the typical stock of that day: did those with faster yearly sales growth do better afterwards?
The slope is then used on later dates only, to see whether it would have reduced the forecast error.

Run: python -m build.growth_test       (writes data/growth_test.json)"""
import json
import numpy as np
import pandas as pd
from build.accounts_test import features
from core import company, data
from core.signals import CLIP


def main():
    X = features(); T = company.table(); T = T[(T.turnover >= 1) & ~T.odd & T.market_cap.notna()]
    P = pd.read_parquet(data.DATA / "prices.parquet", columns=["Ticker", "Date", "Close"]); P = P[(P.Date >= "2024-01-01") & (P.Date <= data.CUTOFF) & P.Ticker.isin(T.index) & (P.Close > 0)]
    C = P.pivot(index="Date", columns="Ticker", values="Close").sort_index().ffill(limit=5); days = C.index; out = {}
    for h in (63, 126, 252):
        rows = []
        for o in pd.date_range("2024-06-30", data.CUTOFF, freq="QE"):
            i = days.searchsorted(o, "right") - 1
            if i + h >= len(days): break
            k = X[X.known <= days[i]].sort_values("end").groupby("Ticker").tail(1).set_index("Ticker"); y = np.log(C.iloc[i + h] / C.iloc[i]); d = k.join((y - y.median()).rename("y"), how="inner").dropna(subset=["y", "revenue_growth", "profit_growth"])
            s = lambda v: float(np.polyfit(v, d.y.clip(-1, 1), 1)[0]); g = d.revenue_growth.clip(*CLIP); rows.append({"i": i, "n": len(d), "typical": float(g.median()), "sales": s(g), "profit": s(d.profit_growth.clip(-1, 1)), "g": (g - g.median()).to_numpy(), "y": d.y.to_numpy()})
        err = lambda m, y: 100 * np.abs(np.exp(m - y) - 1).mean(); R = []
        for r in rows:
            if old := [x["sales"] for x in rows if x["i"] + h <= r["i"]]: R.append((err(0, r["y"]), err(np.mean(old) * r["g"], r["y"])))
        a = np.array([r["sales"] for r in rows]); b = np.array(R)
        out[h] = {"dates": len(rows), "stocks": int(np.mean([r["n"] for r in rows])), "sales_slope": float(a.mean()), "dates_positive": int((a > 0).sum()), "profit_slope": float(np.mean([r["profit"] for r in rows])), "typical_growth": rows[-1]["typical"],
                  "later_dates": len(R), "error_without": float(b[:, 0].mean()), "error_with": float(b[:, 1].mean())}
        print(h, {k: round(v, 4) for k, v in out[h].items()})
    (data.DATA / "growth_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
