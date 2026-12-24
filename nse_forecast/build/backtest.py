"""Walk-forward test: stand at a past date, calibrate on earlier prices only, forecast, compare with what happened.

    python -m build.backtest 0 2  (and 1 2)    statistical models, saved as 19 percentiles each
    python -m build.score                      adds the hybrid model, chooses the blend, writes the results
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from core import advanced
from core.models import calibrate, simulate_all, clean_close, log_returns
from core.data import market_mu
H = [21, 63, 126]
GRID = np.arange(5, 100, 5)
QC = [f"q{g}" for g in GRID]
ORIGINS = pd.to_datetime(["2018-06-29", "2019-06-28", "2020-01-31", "2020-12-31", "2021-10-29", "2022-06-30",
                          "2023-06-30", "2024-06-28", "2024-12-31", "2025-06-30", "2025-12-31", "2026-04-30"])


def one(a):
    t, c = a
    c = clean_close(c); out = []
    for o in ORIGINS:
        past, fut = c[c.index <= o], c[c.index > o]
        if len(past) < 400 or len(fut) < 21 or (o - past.index[-1]).days > 7:
            continue
        try:
            p = calibrate(past.iloc[-1000:], market_mu(o))
        except ValueError:
            continue
        sims = simulate_all(p, 126, 600)      # the five classic models; the two newer ones are fitted below
        x = log_returns(past.iloc[-1000:]).iloc[-756:].to_numpy(); rng = np.random.default_rng(11); m = p.mu_log / 252
        g = advanced.simulate_garch(advanced.fit_garch(x), m, 126, 600, rng)
        r = advanced.simulate_regimes(advanced.one(advanced.fit_regimes(x, 20)), m, 126, 600, rng)
        for k, v in (("GARCH", g), ("Regime", r)):
            sims[k] = p.s0 * np.exp(np.c_[np.zeros(len(v)), v.cumsum(1)])
        for h in H:
            if len(fut) < h:
                continue
            act = float(fut.iloc[h - 1]); s0 = p.s0
            if abs(np.log(act / s0)) > 2.5:      # an unadjusted split, not a price move
                continue
            for k, v in sims.items():
                out.append((t, o, h, k, s0, act, p.mu_log, *np.percentile(v[:, h], GRID)))
    return out


if __name__ == "__main__":
    k, n = int(sys.argv[1]), int(sys.argv[2])
    c = pd.read_parquet(ROOT / "data/companies.parquet")
    ts = sorted(c[(c.Days > 700)].sample(240, random_state=11).Ticker)[k::n]
    d = pd.read_parquet(ROOT / "data/prices.parquet", columns=["Ticker", "Date", "Close"], filters=[("Ticker", "in", ts), ("Date", ">=", pd.Timestamp("2013-01-01"))])
    d["Date"] = d.Date.astype("datetime64[ns]")
    with ProcessPoolExecutor(5) as ex:
        r = [x for o in ex.map(one, [(t, g.set_index("Date").Close) for t, g in d.groupby("Ticker")], chunksize=2) for x in o]
    pd.DataFrame(r, columns=["Ticker", "origin", "days", "model", "s0", "actual", "mu", *QC]).to_parquet(ROOT / f"data/raw/bt{k}.parquet", index=False); print(k, len(r))
