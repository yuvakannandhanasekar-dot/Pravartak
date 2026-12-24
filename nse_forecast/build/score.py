"""Join the walk-forward parts, build the blend, and write backtest.parquet and blend_test.json for the Accuracy page."""
import json
import numpy as np, pandas as pd
from scipy.stats import norm
from build.backtest import GRID, QC
from core.data import DATA
from core.models import CLASSIC, STAT, HYBRID_WEIGHT, WIDEN

KEY = ["Ticker", "origin", "days"]
LATE = pd.Timestamp("2024-12-01")


def load(name):
    d = pd.concat([pd.read_parquet(f) for f in sorted((DATA / "raw").glob(name))], ignore_index=True); d["origin"] = d.origin.astype("datetime64[ns]"); return d


def blended(b, m):
    """Every model's percentiles as log moves, and the blend of them, for the same stocks and dates."""
    m = m[m.model == "ML no macro"].drop_duplicates(KEY).set_index(KEY)
    base = b[b.model == "GBM"][[*KEY, "s0", "actual"]].reset_index(drop=True); ix = pd.MultiIndex.from_frame(base[KEY]); s0 = base.s0.to_numpy()[:, None]; z = norm.ppf(GRID / 100); X = {}
    for k, g in b.groupby("model"):
        X[k] = np.log(g.set_index(KEY).reindex(ix)[QC].to_numpy() / s0)
    a, c, e = (np.log(m.reindex(ix)[k].to_numpy())[:, None] for k in ("p10", "median", "p90"))
    X["Hybrid"] = c + np.where(z < 0, (c - a) * z / norm.ppf(.9), (e - c) * z / norm.ppf(.9))
    ok = np.all([np.isfinite(v).all(1) for v in X.values()], axis=0); base = base[ok].reset_index(drop=True); X = {k: v[ok] for k, v in X.items()}; s0 = s0[ok]
    X["Previous average"] = np.concatenate([X[k] for k in CLASSIC], 1)
    n = round(HYBRID_WEIGHT * len(STAT) / (1 - HYBRID_WEIGHT)); P = np.concatenate([X[k] for k in STAT] + [X["Hybrid"]] * n, 1); md = np.median(P, 1, keepdims=True); X["Average of all"] = md + WIDEN * (P - md)
    return base, X


def main():
    base, X = blended(load("bt[0-9].parquet").dropna(), load("mlbt[0-9].parquet")); s0 = base.s0.to_numpy()[:, None]
    out = [base.assign(model="No change", median=base.s0, p10=np.nan, p90=np.nan)]
    for k, v in X.items():
        q = np.exp(np.percentile(v, [10, 50, 90], axis=1, method="hazen")) * s0[:, 0]; out.append(base.assign(model=k, median=q[1], p10=q[0], p90=q[2]))
    B = pd.concat(out, ignore_index=True); B.to_parquet(DATA / "backtest.parquet", index=False)
    B["err"] = 100 * (B["median"] / B.actual - 1).abs(); B["inside"] = 100.0 * ((B.actual >= B.p10) & (B.actual <= B.p90)); L = B[B.origin >= LATE]
    res = {str(d): {k: {"error": round(float(g.err.median()), 2), "inside": round(float(g.inside.mean()), 1)} for k, g in x.groupby("model") if k in ("Average of all", "Previous average", "No change")} for d, x in L.groupby("days")}
    w = load("mlbt[0-9].parquet").merge(base, on=KEY); w["err"] = 100 * (w["median"] * w.s0 / w.actual - 1).abs()
    res["hybrid_macro"] = {str(d): {"with": round(float(x[x.model == "ML"].err.median()), 2), "without": round(float(x[x.model == "ML no macro"].err.median()), 2)} for d, x in w.groupby("days")}
    f = DATA / "signals.parquet"
    if f.exists():      # one month nobody tuned on
        H = pd.read_parquet(DATA / "holdout.parquet"); s = pd.read_parquet(f); s = s[s.days == 21]; act = H.iloc[21] / H.iloc[0]
        def score(d):
            d = d.join(act.rename("act")).dropna(); y = np.log(d.act); loss = lambda c, p: float((lambda e: np.maximum(p * e, (p - 1) * e).mean())(y - np.log(d[c] / d.s0)))
            return {"error": round(float(100 * (d["median"] / d.s0 / d.act - 1).abs().median()), 2), "inside": round(float(100 * ((d.act >= d.p10 / d.s0) & (d.act <= d.p90 / d.s0)).mean()), 1),
                    "score": round(100 * (loss("p10", .1) + loss("median", .5) + loss("p90", .9)) / 3, 3)}
        c = ["s0", "p10", "median", "p90"]
        res["unseen"] = {"new": score(s[s.model == "Average of all"].set_index("Ticker")[c]), "previous": score(s[s.model.isin(CLASSIC)].groupby("Ticker")[c].mean())}
    (DATA / "blend_test.json").write_text(json.dumps(res, indent=1)); return B, res


if __name__ == "__main__":
    B, res = main(); print(B.pivot_table(index="model", columns="days", values="err", aggfunc="median").round(2)); print(B.pivot_table(index="model", columns="days", values="inside").round(1)); print(json.dumps(res))
