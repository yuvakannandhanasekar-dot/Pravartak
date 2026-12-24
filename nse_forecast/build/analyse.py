"""Measure event impacts, company shocks and macro sensitivities from data/prices.parquet."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from core.models import log_returns, clean_close
D = ROOT / "data"
WIN = [1, 5, 21, 63]


def market():
    m = pd.read_parquet(D / "macro.parquet")
    lr = lambda s: np.log(s.dropna()).diff()
    n = lr(m["Nifty 50"])
    return n.combine_first(lr(m["Sensex"])).dropna()


def one(args):
    t, g, ev, mk, fac = args
    g = g.set_index("Date")
    r = log_returns(g["Close"])
    r = r[r.index >= "2003-01-01"]
    if len(r) < 121:
        return [], [], None
    al = pd.concat([r, mk], axis=1, join="inner"); al.columns = ["r", "m"]
    roll = al.r.rolling(252, min_periods=120)
    beta = (roll.cov(al.m) / al.m.rolling(252, min_periods=120).var()).shift(1).clip(-1, 3)
    res = al.r - beta * al.m
    mu = al.r.rolling(252, min_periods=120).mean().shift(1)
    imp = []
    for e in ev.itertuples():
        i = r.index.searchsorted(e.date)
        if i < 120 or i >= len(r) or (r.index[i] - e.date).days > 4:
            continue
        # market events: total move beyond the stock's normal drift. company events: move beyond the market's.
        x = (al.r - mu.fillna(0) if e.scope == "market" else res).reindex(r.index)
        if e.scope == "company":   # keep genuine crashes that the split filter would drop
            full = np.log(clean_close(g["Close"])).diff().reindex(r.index.union([d for d in g.index if abs((d - e.date).days) < 95]))
            x = full - (beta.reindex(full.index).ffill() * mk.reindex(full.index).fillna(0))
            i = x.index.searchsorted(e.date)
        w = [float(x.iloc[i:i + k].sum()) if i + k <= len(x) else np.nan for k in WIN]
        if np.isfinite(w[0]):
            imp.append((t, e.id, *[100 * np.expm1(v) for v in w]))
    # shocks: unexplained one-day moves
    sd = res.rolling(120, min_periods=60).std().shift(1)
    z = res / sd
    vol = g["Volume"].reindex(res.index); vr = vol / vol.rolling(60, min_periods=20).median().shift(1)
    act = (g["Dividends"].fillna(0) != 0) | (g["Stock Splits"].fillna(0) != 0)
    act = act.reindex(res.index, fill_value=False)
    act = act | act.shift(1, fill_value=False) | act.shift(-1, fill_value=False)
    pick = (z.abs() > 4) & (res.abs() > 0.06) & (vol > 0)
    cum = res.fillna(0).cumsum()
    after = (cum.shift(-21) - cum)
    sh = [(t, d, 100 * np.expm1(al.r[d]), 100 * np.expm1(al.m[d]), 100 * np.expm1(res[d]), z[d], vr.get(d, np.nan),
           bool(act[d]), 100 * np.expm1(after[d]) if np.isfinite(after[d]) else np.nan) for d in res.index[pick]]
    # weekly factor sensitivities, five years, lightly ridged
    w = clean_close(g["Close"]).resample("W-FRI").last()
    y = np.log(w).diff(); y = y[y.abs() < 0.45]
    q = fac.join(y.rename("y"), how="inner").dropna().iloc[-260:]
    b = None
    if len(q) >= 60:
        X = q[fac.columns].to_numpy(); s = X.std(0); Z = (X - X.mean(0)) / s
        yy = q.y.to_numpy() - q.y.mean()
        A = Z.T @ Z + 0.05 * len(q) * np.eye(Z.shape[1]) * 0.2
        c = np.linalg.solve(A, Z.T @ yy); e2 = yy - Z @ c
        se = np.sqrt(np.diag(np.linalg.inv(A)) * e2.var() * len(q) / max(len(q) - 6, 1))
        b = (t, len(q), 1 - e2.var() / yy.var(), *(c / s), *(c / se))
    return imp, sh, b


def factors():
    m = pd.read_parquet(D / "macro.parquet").ffill().resample("W-FRI").last()
    f = pd.DataFrame({"Nifty 50": np.log(m["Nifty 50"]).diff(), "Brent crude": np.log(m["Brent crude"]).diff(),
                      "USD/INR": np.log(m["USD/INR"]).diff(), "Gold": np.log(m["Gold"]).diff(),
                      "US 10-year yield": m["US 10-year yield"].diff()})
    return f.dropna()


if __name__ == "__main__":
    ev = pd.read_csv(D / "events.csv", parse_dates=["date"])
    p = pd.read_parquet(D / "prices.parquet", columns=["Ticker", "Date", "Close", "Volume", "Dividends", "Stock Splits"])
    mk, fac = market(), factors()
    jobs = ((t, g, ev[(ev.scope == "market") | (ev.ticker == t)], mk, fac) for t, g in p.groupby("Ticker"))
    with ProcessPoolExecutor(8) as ex:
        out = list(ex.map(one, jobs, chunksize=20))
    I = pd.DataFrame([x for o in out for x in o[0]], columns=["Ticker", "id", *[f"d{k}" for k in WIN]])
    S = pd.DataFrame([x for o in out for x in o[1]], columns=["Ticker", "Date", "move", "nifty", "own_move", "z", "volume_x", "corp_action", "after_21d"])
    names = list(fac.columns)
    B = pd.DataFrame([o[2] for o in out if o[2]], columns=["Ticker", "weeks", "r2", *names, *[f"t_{n}" for n in names]])
    md = ev[ev.scope == "market"].sort_values("date")
    S = pd.merge_asof(S.sort_values("Date").assign(Date=lambda x: x.Date.astype("datetime64[ns]")),
                      md[["date", "title"]].assign(date=lambda x: x.date.astype("datetime64[ns]")).rename(columns={"title": "near_event"}),
                      left_on="Date", right_on="date", direction="nearest", tolerance=pd.Timedelta(days=3)).drop(columns="date")
    I.to_parquet(D / "event_impacts.parquet", index=False); S.to_parquet(D / "shocks.parquet", index=False); B.to_parquet(D / "betas.parquet", index=False)
    print(len(I), len(S), len(B))
    k = I.merge(ev, on="id")
    print(k.groupby(["id", "date", "title", "direction"])[["d1", "d5", "d21", "d63"]].median().round(1).assign(n=k.groupby(["id", "date", "title", "direction"]).size()).to_string())
