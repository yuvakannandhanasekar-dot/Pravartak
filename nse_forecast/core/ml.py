"""Hybrid model: statistical state variables and macro features feed heavily regularised gradient-boosted trees.

The trees predict the 10th, 50th and 90th percentiles of a stock's move, measured in units of its own current volatility.
One model is shared by all stocks, so each stock borrows strength from the others."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from core import advanced, data

YEAR = 252
QUANT = [0.1, 0.5, 0.9]
HORIZONS = [5, 21, 63, 126, 252]
STOCK = ["mom21", "mom63", "mom126", "mom252", "rel63", "kalman", "vol", "vol_ratio", "vol_vs_year", "from_high", "biggest_move", "beta", "industry63", "turnover"]
MACRO = ["nifty21", "nifty63", "nifty252", "vix", "p_falling", "p_rising", "p_turbulent", "brent63", "inr63", "gold63", "us10y63", "spx63"]
PARAMS = {"objective": "quantile", "num_leaves": 12, "min_data_in_leaf": 1500, "learning_rate": 0.05, "feature_fraction": 0.6, "bagging_fraction": 0.6, "bagging_freq": 1,
          "lambda_l2": 20.0, "verbosity": -1, "seed": 7, "deterministic": True, "force_row_wise": True, "max_bin": 127}
ROUNDS = 120


def panel(end=data.CUTOFF, since="2009-01-01"):
    """Daily log moves (dates x stocks) with price errors and splits removed, and traded value."""
    p = pd.read_parquet(data.DATA / "prices.parquet", columns=["Ticker", "Date", "Close", "Volume"], filters=[("Date", ">=", pd.Timestamp(since)), ("Date", "<=", pd.Timestamp(end))])
    p["Close"] = p.Close.where(p.Close > 0).astype("float32"); p["Volume"] = p.Volume.astype("float32")
    C = p.pivot(index="Date", columns="Ticker", values="Close"); V = p.pivot(index="Date", columns="Ticker", values="Volume"); del p
    C = C[C.notna().sum(axis=1) > 100]; V = V.reindex(C.index)
    first = C.notna().cumsum() > 0
    R = np.log(C.ffill(limit=10)).diff().astype("float32")
    n = R.shift(-1); bad = (R.abs() > .25) & (n.abs() > .25) & ((R + n).abs() < .10)
    R = R.mask(bad | bad.shift(1, fill_value=False) | (R.abs() > .45), 0.0)
    return R.where(first), np.log1p((C * V).rolling(63, min_periods=20).median() / 1e7).astype("float32")


def features(R: pd.DataFrame, turn: pd.DataFrame, at: pd.DatetimeIndex, asof) -> pd.DataFrame:
    """Features for each stock on each date in `at`. The regime model is fitted on Nifty moves up to `asof` only."""
    X = R.fillna(0).to_numpy("float32"); ok = R.notna().to_numpy(); pos = R.index.get_indexer(at)
    n = ok.cumsum(0); cs = np.vstack([np.zeros((1, X.shape[1]), "float64"), X.cumsum(0, dtype="float64")])
    mom = lambda k: np.where(n[pos] >= k, cs[pos + 1] - cs[np.maximum(pos + 1 - k, 0)], np.nan)
    c2 = np.vstack([np.zeros((1, X.shape[1])), (X.astype("float64") ** 2).cumsum(0)])
    vol = lambda k: np.sqrt(np.where(n[pos] >= min(k, 100), (c2[pos + 1] - c2[np.maximum(pos + 1 - k, 0)]) / np.minimum(n[pos], k).clip(1), np.nan) * YEAR)
    ew = lambda hl, a: lfilter([1 - .5 ** (1 / hl)], [1, -.5 ** (1 / hl)], a, axis=0)[pos]
    v252 = vol(252); fast = np.sqrt(ew(12, X.astype("float64") ** 2) * YEAR); gv = np.sqrt(np.maximum(.45 * fast ** 2 + .55 * v252 ** 2, 1e-4))
    M = data.macro(); nif = np.log(M["Nifty 50"].dropna()); nr = nif.diff().dropna()
    mk = nr.reindex(R.index).fillna(0).to_numpy()
    i252 = [slice(max(q - 125, 0), q + 1) for q in pos]
    beta = np.stack([(X[s] * mk[s, None]).sum(0) / ((mk[s] ** 2).sum() + 1e-9) for s in i252])
    big = np.stack([np.abs(X[max(q - 62, 0):q + 1]).max(0) for q in pos])
    high = np.stack([cs[max(q - 251, 0) + 1:q + 2].max(0) - cs[q + 1] for q in pos])
    m63 = mom(63); ind = data.companies().Industry.reindex(R.columns)
    im = pd.DataFrame(m63.T, index=R.columns).groupby(ind).transform("median").T.to_numpy() if ind.notna().any() else np.full_like(m63, np.nan)
    nm = lambda s, k: s.reindex(R.index, method="ffill").diff(k).reindex(at).to_numpy()
    f = {"mom21": mom(21) / gv, "mom63": m63 / gv, "mom126": mom(126) / gv, "mom252": mom(252) / gv, "rel63": (m63 - nm(nif, 63)[:, None]) / gv,
         "kalman": ew(40, X) * YEAR / gv, "vol": np.log(gv), "vol_ratio": np.log(np.maximum(fast, .01) / np.maximum(v252, .01)), "vol_vs_year": np.log(np.maximum(vol(21), .01) / np.maximum(v252, .01)),
         "from_high": high / gv, "biggest_move": big / gv, "beta": beta, "industry63": (im - np.nanmedian(m63, axis=1, keepdims=True)), "turnover": turn.reindex(at).to_numpy()}
    train = nr[nr.index <= pd.Timestamp(asof)]; reg = advanced.fit_regimes(train.iloc[-2000:].to_numpy())
    A, _, _ = advanced.filter_regimes(nr.to_numpy()[None].clip(-.25, .25), reg["mu"], reg["sd"], reg["P"], np.full((1, 3), 1 / 3))
    A = pd.DataFrame(A[0], index=nr.index).reindex(R.index, method="ffill").reindex(at).to_numpy()
    lg = lambda c: np.log(M[c].dropna())
    g = {"nifty21": nm(nif, 21), "nifty63": nm(nif, 63), "nifty252": nm(nif, 252), "vix": M["India VIX"].dropna().reindex(R.index, method="ffill").reindex(at).to_numpy(),
         "p_falling": A[:, 0], "p_rising": A[:, 1], "p_turbulent": A[:, 2], "brent63": nm(lg("Brent crude"), 63), "inr63": nm(lg("USD/INR"), 63), "gold63": nm(lg("Gold"), 63),
         "us10y63": nm(M["US 10-year yield"].dropna(), 63), "spx63": nm(lg("S&P 500"), 63)}
    N = R.shape[1]; keep = (n[pos] >= 120) & ok[pos] & np.isfinite(gv)
    out = pd.DataFrame({"Date": np.repeat(at.to_numpy(), N), "Ticker": np.tile(R.columns.to_numpy(), len(at)), "gv": gv.ravel().astype("float32"), **{k: v.ravel().astype("float32") for k, v in f.items()},
                        **{k: np.repeat(v.astype("float32"), N) for k, v in g.items()}})
    return out[keep.ravel()].reset_index(drop=True)


def target(R: pd.DataFrame, F: pd.DataFrame, h: int) -> np.ndarray:
    """Log move over the next h trading days in units of expected volatility; NaN if it runs past the data."""
    cs = np.vstack([np.zeros((1, R.shape[1])), R.fillna(0).to_numpy("float64").cumsum(0)])
    i, j = R.index.get_indexer(F.Date), R.columns.get_indexer(F.Ticker); e = i + 1 + h; good = e < len(cs)
    y = np.full(len(F), np.nan); y[good] = cs[e[good], j[good]] - cs[i[good] + 1, j[good]]
    return np.clip(y / (F.gv.to_numpy() * np.sqrt(h / YEAR)), -6, 6)


def fit_predict(F, y, test, h, cols, rows=120_000, threads=4) -> np.ndarray:
    """Predicted 10/50/90 percentiles of the log move for `test`."""
    import lightgbm as lgb
    k = np.flatnonzero(np.isfinite(y)); k = np.random.default_rng(7).permutation(k)[:rows]
    A, b, T = F[cols].to_numpy()[k], y[k], test[cols].to_numpy()
    q = np.stack([lgb.train({**PARAMS, "alpha": a, "num_threads": threads}, lgb.Dataset(A, b), ROUNDS).predict(T) for a in QUANT], 1)
    return np.sort(q, 1) * (test.gv.to_numpy() * np.sqrt(h / YEAR))[:, None]
