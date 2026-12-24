"""Train the hybrid model on everything up to 30 October 2026 -> hybrid.parquet (predicted percentiles for every stock)."""
import numpy as np, pandas as pd
from core import data, ml

if __name__ == "__main__":
    R, turn = ml.panel(); at = R.index[np.arange(len(R) - 1, 260, -21)[::-1]]
    F = ml.features(R, turn, at, R.index[-1]); test = F[F.Date == R.index[-1]]; out = []
    for h in ml.HORIZONS:
        q = ml.fit_predict(F, ml.target(R, F, h), test, h, ml.STOCK, threads=8)
        out.append(pd.DataFrame({"Ticker": test.Ticker.to_numpy(), "days": h, "p10": q[:, 0], "median": q[:, 1], "p90": q[:, 2]}))
    H = pd.concat(out); H.to_parquet(data.DATA / "hybrid.parquet", index=False); print(H.groupby("days")[["p10", "median", "p90"]].median(), H.Ticker.nunique())
