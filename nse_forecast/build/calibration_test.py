"""Should the middle price sit closer to today's price, and should the ranges be resized? A test on a date every quarter from 2015.

Settings are chosen on dates up to June 2024 only, whose outcomes were known before the later dates used to check them.

    python -m build.calibration_test stat 0 2   (and 1 2)    the statistical models on past dates
    python -m build.calibration_test ml 0 2     (and 1 2)    the machine-learning hybrid on the same dates
    python -m build.calibration_test score                   chooses, checks and writes data/calibration_test.json
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from build import backtest as B
from core.data import DATA

DATES = pd.date_range("2015-03-31", "2026-06-30", freq="QE")


def job(a):
    B.ORIGINS = DATES; return B.one(a)


def stat(k, n):
    c = pd.read_parquet(DATA / "companies.parquet"); ts = sorted(c[c.Days > 700].sample(240, random_state=23).Ticker)[k::n]
    d = pd.read_parquet(DATA / "prices.parquet", columns=["Ticker", "Date", "Close"], filters=[("Ticker", "in", ts), ("Date", ">=", pd.Timestamp("2010-01-01"))]); d["Date"] = d.Date.astype("datetime64[ns]")
    with ProcessPoolExecutor(5) as ex:
        r = [x for o in ex.map(job, [(t, g.set_index("Date").Close) for t, g in d.groupby("Ticker")], chunksize=1) for x in o]
    pd.DataFrame(r, columns=["Ticker", "origin", "days", "model", "s0", "actual", "mu", *B.QC]).to_parquet(DATA / f"raw/cal{k}.parquet", index=False); print(k, len(r))


def hybrid(k, n):
    from core import ml
    R, turn = ml.panel(); out = []
    for o in DATES[k::n]:
        i = R.index.searchsorted(o, side="right") - 1; at = R.index[np.arange(i, 260, -21)[::-1]]
        F = ml.features(R.iloc[:i + 1], turn.iloc[:i + 1], at, o); test = F[F.Date == R.index[i]]
        for h in B.H:
            q = np.exp(ml.fit_predict(F, ml.target(R.iloc[:i + 1], F, h), test, h, ml.STOCK))
            out.append(pd.DataFrame({"Ticker": test.Ticker, "origin": o, "days": h, "model": "ML no macro", "p10": q[:, 0], "median": q[:, 1], "p90": q[:, 2]}))
        print(o.date(), len(F), flush=True)
    pd.concat(out).to_parquet(DATA / f"raw/mlcal{k}.parquet", index=False)


TUNE, CHECK = pd.Timestamp("2024-06-30"), pd.Timestamp("2024-12-01")      # between them, six-month outcomes would overlap the check
pin = lambda e, p: np.maximum(p * e, (p - 1) * e)
by_date = lambda x, g: float(pd.Series(np.asarray(x)).groupby(g.origin.to_numpy()).mean().mean())      # every date counts equally


def load():
    from build.score import blended, load as read
    base, X = blended(read("cal[0-9].parquet").dropna(), read("mlcal[0-9].parquet")); q = np.percentile(X["Average of all"], [10, 50, 90], axis=1, method="hazen")
    b = base.assign(y=np.log(base.actual / base.s0), m=q[1], lo=q[1] - q[0], hi=q[2] - q[1]); b["v"] = np.log((b.lo + b.hi) / np.sqrt(b.days)); return b


def fit_middle(g):
    K = np.arange(0, 1.51, .05); return float(K[np.argmin([by_date(np.abs(g.y - k * g.m), g) for k in K])])


def fit_side(g, k, side, slope):
    """Stretch of one side of the range: exp(a + b * (v - v0)), so calm and jumpy stocks can differ."""
    from scipy.optimize import minimize
    e, w, p, v = (g.y - k * g.m).to_numpy(), g[side].to_numpy(), .1 if side == "lo" else .9, (g.v - V0).to_numpy(); sg = -1 if side == "lo" else 1
    f = lambda x: by_date(pin(e - sg * w * np.exp(x[0] + (x[1] * v if slope else 0)), p), g)
    r = min((minimize(f, [a, 0.] if slope else [a], method="Nelder-Mead", options={"xatol": .002, "fatol": 1e-7}) for a in (-.1, .1)), key=lambda r: r.fun).x
    return [float(r[0]), float(r[1]) if slope else 0.]


def fit(g, middle, ranges):
    k = fit_middle(g) if middle else 1.
    return {"k": k, **{s: fit_side(g, k, s, ranges == "slope") if ranges else [0., 0.] for s in ("lo", "hi")}}


def apply(g, c):
    m = c["k"] * g.m; f = lambda s: g[s] * np.exp(c[s][0] + c[s][1] * (g.v - V0)); return m - f("lo"), m, m + f("hi")


def score(g, q):
    a, m, z = q; e = 100 * np.abs(np.exp(m - g.y) - 1); inside = (g.y >= a) & (g.y <= z); t = pd.qcut(g.v.rank(method="first"), 3, labels=["calm", "middle", "jumpy"])
    return {"error": float(e.median()), "middle_loss": 100 * by_date(np.abs(g.y - m), g), "range_loss": 100 * by_date(pin(g.y - a, .1) + pin(g.y - z, .9), g), "inside": 100 * float(inside.mean()), **{f"inside_{n}": 100 * float(inside[t == n].mean()) for n in ("calm", "middle", "jumpy")}}


V0 = -2.75      # a typical stock's log width
PLANS = {"now": (False, None), "middle": (True, None), "ranges": (False, "level"), "ranges_by_stock": (False, "slope"), "both": (True, "slope")}


def judge():
    import json
    b = load(); T, L = b[b.origin <= TUNE], b[b.origin >= CHECK]; out = {"tune_dates": int(T.origin.nunique()), "check_dates": int(L.origin.nunique()), "forecasts": len(b)}
    for h in B.H:
        t, l = T[T.days == h], L[L.days == h]; r = {}
        for n, (mid, rng) in PLANS.items():
            c = fit(t, mid, rng); cv = []
            for y in sorted(t.origin.dt.year.unique()):      # leave a year out, inside the tuning dates
                o = t[t.origin.dt.year == y]; q = apply(o, fit(t[t.origin.dt.year != y], mid, rng)); cv.append((o.origin.nunique(), 100 * by_date(np.abs(o.y - q[1]), o), 100 * by_date(pin(o.y - q[0], .1) + pin(o.y - q[2], .9), o)))
            w = np.array(cv); r[n] = {"settings": c, "left_out": {"middle_loss": float(np.average(w[:, 1], weights=w[:, 0])), "range_loss": float(np.average(w[:, 2], weights=w[:, 0]))}, "check": score(l, apply(l, c))}
        zero = l.assign(m=0.); r["no_change"] = {"check": {"error": float((100 * np.abs(np.exp(-l.y) - 1)).median()), "middle_loss": 100 * by_date(np.abs(l.y), l)}, "left_out": {"middle_loss": 100 * by_date(np.abs(t.y), t)}}
        d = pd.DataFrame({"o": l.origin, "now": np.abs(l.y - l.m), "new": np.abs(l.y - r["both"]["settings"]["k"] * l.m)}).groupby("o").mean(); r["check_dates_middle_better"] = f"{int((d.new < d.now).sum())} of {len(d)}"
        g = b[b.days == h]; i = (100. * ((g.y >= g.m - g.lo) & (g.y <= g.m + g.hi))).groupby(g.origin).mean()
        r["all_dates"] = {"dates": len(i), "error": float((100 * np.abs(np.exp(g.m - g.y) - 1)).median()), "error_no_change": float((100 * np.abs(np.exp(-g.y) - 1)).median()), "inside": float(i.mean()), "worst_inside": float(i.min()), "worst_date": str(i.idxmin().date())}; out[str(h)] = r
    (DATA / "calibration_test.json").write_text(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    if sys.argv[1] == "score":
        r = judge(); print({k: v for k, v in r.items() if not isinstance(v, dict)})
        for h in ("21", "63", "126"):
            print(h, r[h]["check_dates_middle_better"])
            for n, x in r[h].items():
                if isinstance(x, dict) and "check" in x: print(f"  {n:16}", "settings", {k: np.round(v, 2).tolist() for k, v in x.get("settings", {}).items()}, "| left out", {k: round(v, 3) for k, v in x["left_out"].items()}, "| check", {k: round(v, 2) for k, v in x["check"].items()})
    else:
        {"stat": stat, "ml": hybrid}[sys.argv[1]](int(sys.argv[2]), int(sys.argv[3]))
