"""Buying and selling costs, profit or loss across simulated paths, and the models' best days."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Costs:
    """NSE delivery trades. Rates change with each Budget, so all are editable in the app."""
    brokerage_pct: float = 0.0
    stt_pct: float = 0.1            # both sides
    stamp_pct: float = 0.015        # buy side
    exchange_pct: float = 0.0031    # exchange and SEBI turnover fees
    gst_pct: float = 18.0           # on brokerage and exchange fees
    dp_rs: float = 15.34            # flat, per sell

    def buy(self, value):
        fee = value * (self.brokerage_pct + self.exchange_pct) / 100
        return value * (self.stt_pct + self.stamp_pct) / 100 + fee * (1 + self.gst_pct / 100)

    def sell(self, value):
        fee = value * (self.brokerage_pct + self.exchange_pct) / 100
        return value * self.stt_pct / 100 + fee * (1 + self.gst_pct / 100) + self.dp_rs


def net_profit(buy_price, sell_price, qty: int, costs: Costs):
    b, s = np.asarray(buy_price) * qty, np.asarray(sell_price) * qty
    return s - costs.sell(s) - b - costs.buy(b)


def evaluate(paths: np.ndarray, buy_i: int, sell_i: int, qty: int, costs: Costs, buy_price: float | None = None) -> dict:
    """Buy at day index buy_i (or at a known price), sell at sell_i, on every path."""
    bp = np.full(len(paths), buy_price) if buy_price else paths[:, buy_i]
    pl = net_profit(bp, paths[:, sell_i], qty, costs)
    q = np.percentile(pl, [10, 50, 90]); mid = float(pl[(pl >= q[0]) & (pl <= q[2])].mean())      # the average once the best and worst tenth are set aside
    cost = float(np.median(bp) * qty)
    return {"buy_price": float(np.median(bp)), "sell_price": float(np.median(paths[:, sell_i])), "invested": cost,
            "p10": float(q[0]), "median": float(q[1]), "p90": float(q[2]), "p_profit": float((pl > 0).mean()),
            "mean80": mid, "mean80_pct": 100 * mid / cost, "return_pct": 100 * float(q[1]) / cost,
            "charges": float(costs.buy(cost) + costs.sell(np.median(paths[:, sell_i]) * qty))}


def sell_curve(paths, buy_i, qty, costs, buy_price=None) -> pd.DataFrame:
    bp = (np.full(len(paths), buy_price) if buy_price else paths[:, buy_i])[:, None]
    pl = net_profit(bp, paths[:, buy_i + 1:], qty, costs)
    q = np.percentile(pl, [10, 50, 90], axis=0)
    return pd.DataFrame({"i": np.arange(buy_i + 1, paths.shape[1]), "p10": q[0], "median": q[1], "p90": q[2],
                         "p_profit": (pl > 0).mean(axis=0)})


def projection(paths, buy_i, sell_i, qty, costs, buy_price=None) -> pd.DataFrame:
    """Net profit or loss, after charges, if sold on each day from the buy day to the sell day. The buy day itself shows the charges alone."""
    bp = (np.full(len(paths), buy_price) if buy_price else paths[:, buy_i])[:, None]
    q = np.percentile(net_profit(bp, paths[:, buy_i:sell_i + 1], qty, costs), [10, 25, 50, 75, 90], axis=0)
    return pd.DataFrame(q.T, columns=["low", "q25", "mid", "q75", "high"], index=np.arange(buy_i, sell_i + 1))


def _smooth(x, k=5):
    return pd.Series(x).rolling(k, center=True, min_periods=1).mean().to_numpy()


def best_sell(paths, buy_i, qty, costs, buy_price=None) -> dict:
    c = sell_curve(paths, buy_i, qty, costs, buy_price)
    m, p = _smooth(c["median"]), _smooth(c.p_profit)
    k = int(np.argmax(m)); s = int(np.argmax(p))
    return {"i": int(c.i[k]), "median": float(c["median"][k]), "p_profit": float(c.p_profit[k]), "p10": float(c.p10[k]), "p90": float(c.p90[k]),
            "safest_i": int(c.i[s]), "safest_p": float(c.p_profit[s]), "at_end": k >= len(c) - 5, "curve": c}


def best_buy(paths, first_i, sell_i) -> dict:
    """Day in [first_i, sell_i) with the lowest typical price, and how often waiting would really have been cheaper."""
    med = _smooth(np.median(paths[:, first_i:sell_i], axis=0), 3)
    k = int(np.argmin(med)) if med.min() < med[0] * 0.999 else 0
    i = first_i + k
    return {"i": i, "price": float(np.median(paths[:, i])), "now": float(np.median(paths[:, first_i])),
            "saving_pct": 100 * float(1 - np.median(paths[:, i]) / np.median(paths[:, first_i])),
            "p_cheaper": float((paths[:, i] < paths[:, first_i]).mean()) if k else 0.0}


def target_hit(paths, buy_i, sell_i, target_pct, buy_price=None) -> dict:
    """Chance the close reaches a target gain (or loss, if negative) at least once, and the typical day it does."""
    bp = np.full(len(paths), buy_price) if buy_price else paths[:, buy_i]
    x = paths[:, buy_i + 1:sell_i + 1] / bp[:, None] - 1
    h = x >= target_pct / 100 if target_pct >= 0 else x <= target_pct / 100
    any_ = h.any(axis=1)
    return {"p": float(any_.mean()), "i": int(buy_i + 1 + np.median(h[any_].argmax(axis=1))) if any_.any() else None}
