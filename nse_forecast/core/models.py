"""Eight price models, calibrated on daily closes and simulated day by day, and the weighted blend of them.

The seven statistical models share one estimate of long-run drift, because a stock's own past mean return is mostly noise:
three years of data on a 35%-volatility stock gives a standard error of about 20 points a year. The
stock's own mean is therefore shrunk towards the market's long-run growth (see `calibrate`).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import warnings
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from core import advanced

YEAR = 252
CLASSIC = ["GBM", "ABM", "Heston", "Merton", "ARIMA"]
STAT = CLASSIC + ["GARCH", "Regime"]
MODELS = STAT + ["Hybrid"]
HYBRID_WEIGHT = 0.5     # chosen on test dates up to June 2024, then checked on later ones (build/score.py)
WIDEN = 1.1             # ranges were too narrow in tests, so the blend is stretched around its middle
LABELS = {"GBM": "Geometric Brownian motion", "ABM": "Arithmetic Brownian motion",
          "Heston": "Heston stochastic volatility", "Merton": "Merton jump diffusion", "ARIMA": "ARIMA",
          "GARCH": "GARCH volatility", "Regime": "Regime switching", "Hybrid": "Machine-learning hybrid"}
TAU = 0.10          # how far (sd, per year) a stock's true drift is allowed to sit from the market's
MIN_DAYS = 120


@dataclass
class Params:
    s0: float
    mu_log: float            # shrunk annual log drift
    raw_mu_log: float        # the stock's own unshrunk mean
    weight: float            # weight given to the stock's own history
    sigma: float             # annual volatility
    lam: float; mu_j: float; sig_j: float; sig_d: float          # Merton
    v0: float; kappa: float; theta: float; xi: float; rho: float  # Heston (annual variance units)
    arma: dict = field(default_factory=dict)
    n_days: int = 0
    garch: dict | None = None
    regime: dict | None = None
    hybrid: dict | None = None      # {"days": [...], "q": 3 x days array of 10/50/90 percentile log moves}


def clean_close(close: pd.Series) -> pd.Series:
    """Drop one-day price errors: a jump over 25% that is undone the next day."""
    c = close.dropna()
    c = c[c > 0].astype(float)
    for _ in range(2):
        if len(c) < 3:
            return c
        r = np.log(c).diff()
        nxt = r.shift(-1)
        bad = (r.abs() > 0.25) & (nxt.abs() > 0.25) & ((r + nxt).abs() < 0.10)
        if not bad.any():
            break
        c = c[~bad]
    return c


def log_returns(close: pd.Series) -> pd.Series:
    """Daily log returns. Moves over 45% are treated as splits/demergers, not trading, and dropped."""
    r = np.log(clean_close(close)).diff().dropna()
    return r[r.abs() < 0.45]


def _fit_arma(x: np.ndarray) -> dict:
    """Pick the best ARIMA(p,1,q) on log price by AIC; x is the demeaned return series."""
    from statsmodels.tsa.arima.model import ARIMA
    best = {"order": (0, 1, 0), "ar": [], "ma": [], "sd": float(np.std(x)), "tail": [], "etail": []}
    n = len(x)
    best_aic = n * np.log(np.var(x) + 1e-12) + 2
    for p, q in [(1, 0), (0, 1), (2, 0), (1, 1)]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = ARIMA(x * 100, order=(p, 0, q), trend="n").fit(method_kwargs={"maxiter": 40})
            sd = float(np.sqrt(f.params[-1])) / 100
            aic = n * np.log(sd ** 2 + 1e-12) + 2 * (p + q + 1)
            ar, ma = list(map(float, f.arparams)), list(map(float, f.maparams))
            if aic < best_aic and np.all(np.abs(np.roots([1, *(-np.array(ar))])) < 0.98 if ar else True):
                best_aic = aic
                best = {"order": (p, 1, q), "ar": ar, "ma": ma, "sd": sd,
                        "tail": list(map(float, x[-2:])), "etail": list(map(float, f.resid[-2:] / 100))}
        except Exception:
            continue
    return best


def calibrate(close: pd.Series, market_mu: float, years: float = 3.0, arima: bool = True, extra_models: bool = False) -> Params:
    c = clean_close(close)
    r = log_returns(close).iloc[-int(years * YEAR):]
    if len(r) < MIN_DAYS:
        raise ValueError(f"Only {len(r)} days of history; at least {MIN_DAYS} are needed.")
    x = r.to_numpy()
    recent = x[-YEAR:]
    sigma = float(max(np.std(recent, ddof=1), 1e-4) * np.sqrt(YEAR))

    raw = float(x.mean() * YEAR)
    se2 = float(np.var(x) * YEAR / (len(x) / YEAR))
    w = TAU ** 2 / (TAU ** 2 + se2)
    mu = w * raw + (1 - w) * market_mu

    # Merton: days beyond 3.5 robust standard deviations count as jumps
    med = np.median(x)
    rob = 1.4826 * np.median(np.abs(x - med)) + 1e-6
    j = np.abs(x - med) > 3.5 * rob
    lam = float(j.sum() / len(x) * YEAR)
    mu_j = float((x[j] - med).mean()) if j.any() else 0.0
    sig_j = float((x[j] - med).std()) if j.sum() > 2 else 0.03
    sig_d = float(np.std(x[~j]) * np.sqrt(YEAR))

    # Heston: moments of rolling 21-day realised variance
    v = pd.Series(x ** 2 * YEAR)
    rv = v.rolling(21).mean().dropna()
    theta = float(np.mean(recent ** 2) * YEAR)
    v0 = float(v.ewm(alpha=0.06).mean().iloc[-1])
    v0 = float(np.clip(v0, 0.25 * theta, 4 * theta))
    m = rv.iloc[::21].to_numpy()
    ac = np.corrcoef(m[:-1], m[1:])[0, 1] if len(m) > 6 else 0.5
    kappa = float(np.clip(-np.log(np.clip(ac if np.isfinite(ac) else 0.5, 0.05, 0.95)) * 12, 1.0, 15.0))
    xi = float(np.clip(np.std(m) * np.sqrt(2 * kappa / max(theta, 1e-6)), 0.1, 2.0)) if len(m) > 3 else 0.4
    dv = np.diff(v.ewm(alpha=0.06).mean().to_numpy())
    rho = float(np.clip(np.corrcoef(x[1:], dv)[0, 1], -0.9, 0.9)) if len(x) > 30 else -0.3

    arma = _fit_arma((x - x.mean())[-500:]) if arima else {}
    return Params(float(c.iloc[-1]), mu, raw, w, sigma, lam, mu_j, sig_j, sig_d,
                  v0, kappa, theta, xi, rho if np.isfinite(rho) else 0.0, arma, len(x),
                  advanced.fit_garch(x) if extra_models else None, advanced.one(advanced.fit_regimes(x)) if extra_models else None)


def simulate(model: str, p: Params, days: int, n: int = 4000, seed: int = 7,
             s0: float | None = None, extra: np.ndarray | None = None) -> np.ndarray:
    """Price paths of shape (n, days + 1). `extra` is an added log drift per day (event scenarios)."""
    rng = np.random.default_rng(seed)
    s0 = float(s0 or p.s0)
    dt = 1 / YEAR
    extra = np.zeros(days) if extra is None else np.asarray(extra, float)[:days]
    if model in ("GARCH", "Regime", "Hybrid"):
        m = p.mu_log * dt
        if model == "Regime":
            inc = advanced.simulate_regimes(p.regime, m, days, n, rng)
        else:
            inc = advanced.simulate_garch(p.garch, m, days, n, rng)
        cum = np.cumsum(inc, axis=1)
        if model == "Hybrid":
            cum = fit_to_hybrid(cum, p.hybrid, m)
        path = s0 * np.exp(np.clip(cum, -12, 12) + np.cumsum(extra))
        return np.concatenate([np.full((n, 1), s0), path], axis=1)
    half = n // 2
    z = rng.standard_normal((half, days))
    z = np.concatenate([z, -z])                       # antithetic pairs steady the averages
    n = len(z)
    m = p.mu_log * dt                                 # daily median log growth, common to all models

    if model == "GBM":
        inc = m + p.sigma * np.sqrt(dt) * z
    elif model == "ABM":
        # constant rupee drift and rupee volatility; a price cannot go below one paisa
        a = s0 * (np.expm1(p.mu_log + 0.5 * p.sigma ** 2) * dt + extra)
        path = s0 + np.cumsum(a + s0 * p.sigma * np.sqrt(dt) * z, axis=1)
        path = np.maximum(path, 0.01)
        return np.concatenate([np.full((n, 1), s0), path], axis=1)
    elif model == "Merton":
        k = rng.poisson(p.lam * dt, (n, days))
        jump = k * p.mu_j + np.sqrt(k) * p.sig_j * rng.standard_normal((n, days))
        inc = m - p.lam * p.mu_j * dt + p.sig_d * np.sqrt(dt) * z + jump
    elif model == "Heston":
        z2 = p.rho * z + np.sqrt(1 - p.rho ** 2) * rng.standard_normal((n, days))
        v = np.full(n, p.v0)
        inc = np.empty((n, days))
        for t in range(days):
            vp = np.maximum(v, 0)
            # drift is centred on the long-run variance so all models share the same median growth
            inc[:, t] = m - 0.5 * (vp - p.theta) * dt + np.sqrt(vp * dt) * z[:, t]
            v = v + p.kappa * (p.theta - vp) * dt + p.xi * np.sqrt(vp * dt) * z2[:, t]
    elif model == "ARIMA":
        a = p.arma or {"ar": [], "ma": [], "sd": p.sigma * np.sqrt(dt), "tail": [], "etail": []}
        b, den = np.r_[1.0, a["ma"]], np.r_[1.0, -np.array(a["ar"])]
        e = a["sd"] * z
        if len(b) > 1 or len(den) > 1:
            from scipy.signal import lfiltic
            y, x = a["tail"][::-1], a["etail"][::-1]
            zi = lfiltic(b, den, y[:len(den) - 1], x[:len(b) - 1])
            e, _ = lfilter(b, den, e, axis=1, zi=np.tile(zi, (n, 1)))
        inc = m + e
    else:
        raise ValueError(model)
    path = s0 * np.exp(np.cumsum(inc + extra, axis=1))
    return np.concatenate([np.full((n, 1), s0), path], axis=1)


def fit_to_hybrid(cum: np.ndarray, hy: dict, m: float) -> np.ndarray:
    """Reshape simulated paths so that each day's 10/50/90 percentiles match the hybrid model's prediction."""
    t = np.arange(1, cum.shape[1] + 1); d = np.r_[0, hy["days"]]; lo, mid, hi = (np.r_[0, q] for q in np.asarray(hy["q"]))
    last = d[-1]; root = np.sqrt(np.minimum(t, last)); far = np.sqrt(np.maximum(t / last, 1))
    M = np.interp(t, d, mid) + m * np.maximum(t - last, 0)
    up, dn = (np.interp(root, np.sqrt(d), w) * far for w in (hi - mid, mid - lo))
    a, b, c = np.percentile(cum, [10, 50, 90], axis=0); x = cum - b
    return M + np.where(x > 0, x * up / np.maximum(c - b, 1e-9), x * dn / np.maximum(b - a, 1e-9))


def available(p: Params) -> list[str]:
    return [k for k in MODELS if k in CLASSIC or getattr(p, k.lower()) is not None]


def simulate_all(p: Params, days: int, n: int = 4000, seed: int = 7, s0=None, extra=None, models=None) -> dict:
    return {k: simulate(k, p, days, n, seed + MODELS.index(k), s0, extra) for k in (models or available(p))}


def blend(sims: dict, size: int = 20000) -> np.ndarray:
    """Weighted pool of simulated futures: half from the hybrid when it exists, the rest shared equally, widened slightly."""
    st = [k for k in sims if k != "Hybrid"]; w = HYBRID_WEIGHT if "Hybrid" in sims else 0.0
    each = lambda x, k: x[np.linspace(0, len(x), k, endpoint=False).astype(int)]     # evenly spaced keeps mirrored pairs balanced
    parts = [each(sims[k], max(2, round(size * (1 - w) / len(st)))) for k in st]
    if w:
        parts.append(each(sims["Hybrid"], round(size * w)))
    L = np.log(np.clip(np.concatenate(parts), 1e-4, 1e12).astype("float32")); m = np.median(L, axis=0)
    return np.exp(m + WIDEN * (L - m))


def summary(paths: np.ndarray) -> pd.DataFrame:
    q = np.percentile(paths, [10, 25, 50, 75, 90], axis=0)
    return pd.DataFrame({"p10": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p90": q[4],
                         "mean": paths.mean(axis=0)})
