"""GARCH and regime-switching models. Both share the common drift in core.models, so they differ in risk, not in optimism."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

YEAR = 252
STATES = ["Falling", "Rising", "Turbulent"]


# ---------- GARCH: volatility clusters, falls raise it more than rises, and real past surprises give fat tails ----------

def garch_filter(x, a, g, b, lr):
    """Daily variance path h[0..n] (h[n] is tomorrow's) for given parameters and long-run variance lr."""
    shock = (a + g * (x < 0)) * x * x
    w = lr * (1 - a - g / 2 - b)
    h, _ = lfilter([1.0], [1.0, -b], w + shock, zi=[b * lr])
    return np.r_[lr, h]


def fit_garch(x: np.ndarray) -> dict:
    """GJR-GARCH(1,1) with Student-t surprises; the long-run variance is tied to the sample's."""
    x = np.clip(x - x.mean(), -0.25, 0.25); lr = float(np.mean(x * x)) + 1e-10

    def unpack(u):
        s = 0.995 / (1 + np.exp(-u[0]))                         # total persistence
        r = np.exp(u[1:3]); k = 1 + r.sum()                     # split between news, bad news and memory
        a, g2 = s * r[0] / k, s * r[1] / k
        return a, 2 * g2, s - a - g2, 2.5 + np.exp(np.clip(u[3], -5, 5))

    def nll(u):
        a, g, b, nu = unpack(np.clip(u, -8, 8))
        h = np.maximum(garch_filter(x, a, g, b, lr)[:-1], 1e-10)
        ll = gammaln((nu + 1) / 2) - gammaln(nu / 2) - .5 * np.log(np.pi * (nu - 2) * h) - (nu + 1) / 2 * np.log1p(x * x / (h * (nu - 2)))
        # weak pull towards typical equity values, so short histories stay sensible
        return -ll.sum() + .5 * ((u[0] - 3.5) ** 2 / 4 + (u[1] + 2.6) ** 2 + (u[2] + 3.0) ** 2 + (u[3] - 1.0) ** 2)

    u = minimize(nll, [3.5, -2.6, -3.0, 1.0], method="L-BFGS-B", options={"maxiter": 40}).x
    a, g, b, nu = unpack(np.clip(u, -8, 8))
    h = garch_filter(x, a, g, b, lr)
    z = x / np.sqrt(h[:-1]); z = np.clip((z - z.mean()) / (z.std() + 1e-9), -8, 8)
    return {"alpha": a, "gamma": g, "beta": b, "nu": nu, "long": lr, "now": float(h[-1]), "z": z.astype("float32")}


def simulate_garch(p: dict, m: float, days: int, n: int, rng) -> np.ndarray:
    """Daily log moves. Surprises are drawn from the stock's own past ones."""
    z = p["z"][rng.integers(0, len(p["z"]), (n, days))]
    w = p["long"] * (1 - p["alpha"] - p["gamma"] / 2 - p["beta"])
    h = np.full(n, p["now"]); out = np.empty((n, days))
    for t in range(days):
        e = np.clip(np.sqrt(h) * z[:, t], -.4, .4)          # exchanges halt trading well before moves this large
        out[:, t] = m + e
        h = np.minimum(w + (p["alpha"] + p["gamma"] * (e < 0)) * e * e + p["beta"] * h, 25 * p["long"])
    return out


# ---------- Regimes: a hidden Markov model with falling, rising and turbulent states ----------

def _emission(x, mu, sd):
    d = (x[..., None] - mu[:, None, :]) / sd[:, None, :]
    return np.exp(-.5 * d * d) / sd[:, None, :] + 1e-300


def filter_regimes(x, mu, sd, P, pi):
    """Probability of each state each day, using only data up to that day. x is (stocks, days)."""
    B = _emission(x, mu, sd); N, T, K = B.shape
    A = np.empty_like(B); c = np.empty((N, T)); a = pi * B[:, 0]
    for t in range(T):
        if t:
            a = np.einsum("nk,nkj->nj", a, P) * B[:, t]
        c[:, t] = a.sum(1); a = a / c[:, t, None]; A[:, t] = a
    return A, B, c


def fit_regimes(X: np.ndarray, iters: int = 30) -> dict:
    """Baum-Welch for a batch of stocks at once. X is (stocks, days) of daily log moves."""
    X = np.clip(np.atleast_2d(X), -0.25, 0.25); N, T = X.shape
    s = X.std(1, keepdims=True) + 1e-6; m0 = X.mean(1, keepdims=True)
    mu = m0 + s * np.array([-.1, .1, -.05]); sd = s * np.array([.8, .7, 1.8])
    stay = np.array([.97, .97, .93]); P = np.tile(np.diag(stay) + (1 - np.eye(3)) * ((1 - stay) / 2)[:, None], (N, 1, 1)); pi = np.full((N, 3), 1 / 3)
    prior = 20 * P                                             # keeps regimes lasting weeks, not flipping daily
    for _ in range(iters):
        A, B, c = filter_regimes(X, mu, sd, P, pi)
        b = np.ones((N, 3)); G = np.empty_like(A); G[:, -1] = A[:, -1]; xi = np.zeros_like(P)
        for t in range(T - 2, -1, -1):
            w = B[:, t + 1] * b / c[:, t + 1, None]
            xi += A[:, t, :, None] * P * w[:, None, :]
            b = np.einsum("nkj,nj->nk", P, w); G[:, t] = A[:, t] * b
        n = G.sum(1)
        P = xi + prior; P /= P.sum(2, keepdims=True); pi = G[:, 0]
        mu = (np.einsum("ntk,nt->nk", G, X) + 20 * m0) / (n + 20)
        v = np.einsum("ntk,ntk->nk", G, (X[..., None] - mu[:, None]) ** 2)
        sd = np.sqrt((v + 20 * s * s) / (n + 20))
    A, _, _ = filter_regimes(X, mu, sd, P, pi)
    # name the states: the most volatile is Turbulent, the others are ordered by direction
    turb = sd.argmax(1); rest = np.array([[k for k in range(3) if k != q] for q in turb])
    up = np.take_along_axis(mu, rest, 1).argsort(1); order = np.c_[np.take_along_axis(rest, up, 1), turb]
    i = np.arange(N)[:, None]; mu, sd, n = mu[i, order], sd[i, order], n[i, order]
    P = P[i[:, :, None], order[:, :, None], order[:, None, :]]
    st = np.stack([np.linalg.matrix_power(p, 400)[0] for p in P])
    # state directions are very noisy, so keep only the share the evidence supports (true gaps of about 30 points a year)
    se2 = sd ** 2 * YEAR ** 2 / np.maximum(n, 1); w = .3 ** 2 / (.3 ** 2 + se2)
    tilt = w * (mu - (st * mu).sum(1, keepdims=True)); tilt -= (st * tilt).sum(1, keepdims=True)
    return {"tilt": tilt, "sd": sd, "P": P, "now": A[:, -1][i, order], "share": st, "mu": mu}


def one(r: dict, i: int = 0) -> dict:
    return {k: v[i] for k, v in r.items()}


def simulate_regimes(p: dict, m: float, days: int, n: int, rng) -> np.ndarray:
    cum = p["P"].cumsum(1); s = np.searchsorted(p["now"].cumsum(), rng.random(n) * .999999).clip(0, 2)
    half = rng.standard_normal((n - n // 2, days)); z = np.concatenate([half, -half])[:n]; u = rng.random((n, days)); out = np.empty((n, days))
    for t in range(days):
        s = (u[:, t, None] > cum[s]).sum(1).clip(0, 2)
        out[:, t] = m + p["tilt"][s] + p["sd"][s] * z[:, t]
    return out
