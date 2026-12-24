"""Forecast every stock from 30 October 2026 with every model and the blend -> signals.parquet (used by the screener)."""
import sys, json, dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from core.models import blend, calibrate, simulate_all
from core.service import hybrid
from core.data import market_mu
H = [21, 63, 126, 252]


def one(a):
    t, c, mu = a
    try:
        p = calibrate(c, mu, extra_models=True)
    except ValueError:
        return []
    p.hybrid = hybrid(t); out = []; sims = simulate_all(p, 252, 1000); sims["Average of all"] = blend(sims, 4000)
    for m, x in sims.items():
        for h in H:
            q = np.percentile(x[:, h], [10, 50, 90])
            out.append((t, m, h, p.s0, *q, float((x[:, h] > p.s0).mean()), p.sigma, p.mu_log))
    return out


if __name__ == "__main__":
    k, n = int(sys.argv[1]), int(sys.argv[2])
    d = pd.read_parquet(ROOT / "data/prices.parquet", columns=["Ticker", "Date", "Close"], filters=[("Date", ">=", pd.Timestamp("2023-06-01"))])
    ts = sorted(d.Ticker.unique())[k::n]
    jobs = [(t, g.set_index("Date").Close, market_mu()) for t, g in d[d.Ticker.isin(ts)].groupby("Ticker")]
    with ProcessPoolExecutor(5) as ex:
        r = [x for o in ex.map(one, jobs, chunksize=10) for x in o]
    s = pd.DataFrame(r, columns=["Ticker", "model", "days", "s0", "p10", "median", "p90", "p_up", "sigma", "mu"])
    s.to_parquet(ROOT / f"data/raw/signals{k}.parquet", index=False); print(k, s.Ticker.nunique())
