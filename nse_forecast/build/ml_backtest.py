"""Walk-forward test of the hybrid model. Run parts k of n at the same time: python -m build.ml_backtest 0 3"""
import sys
import numpy as np, pandas as pd
from build.backtest import ORIGINS
from core import ml
from core.data import DATA

if __name__ == "__main__":
    k, n = int(sys.argv[1]), int(sys.argv[2]); R, turn = ml.panel(); out = []   # "ML no macro" is the version the app uses; "ML" adds macro features
    for o in ORIGINS[k::n]:
        i = R.index.searchsorted(o, side="right") - 1
        at = R.index[np.arange(i, 260, -21)[::-1]]              # month-spaced snapshots ending at the test date
        F = ml.features(R.iloc[:i + 1], turn.iloc[:i + 1], at, o); test = F[F.Date == R.index[i]]
        for h in (21, 63, 126):
            y = ml.target(R.iloc[:i + 1], F, h)                 # targets that end after the test date are NaN, so unused
            for v, cols in (("ML", ml.STOCK + ml.MACRO), ("ML no macro", ml.STOCK)):
                q = np.exp(ml.fit_predict(F, y, test, h, cols))
                out.append(pd.DataFrame({"Ticker": test.Ticker, "origin": o, "days": h, "model": v, "p10": q[:, 0], "median": q[:, 1], "p90": q[:, 2]}))
        print(o.date(), len(F), flush=True)
    pd.concat(out).to_parquet(DATA / f"raw/mlbt{k}.parquet", index=False)
