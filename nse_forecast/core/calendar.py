"""Trading days. Past days come from the data; future days are weekdays minus fixed-date NSE holidays.

Festival holidays that move each year (Holi, Diwali, Eid and others) are not known here, so a future
date can be off by a few sessions.
"""
import pandas as pd

FIXED = {(1, 26), (4, 14), (5, 1), (8, 15), (10, 2), (12, 25)}
EXTRA = {"2026-11-10", "2026-11-24"}  # NSE closures seen in the data after the cutoff


def future_days(after, end) -> pd.DatetimeIndex:
    d = pd.bdate_range(pd.Timestamp(after) + pd.Timedelta(days=1), pd.Timestamp(end))
    return d[[(x.month, x.day) not in FIXED and str(x.date()) not in EXTRA for x in d]]
