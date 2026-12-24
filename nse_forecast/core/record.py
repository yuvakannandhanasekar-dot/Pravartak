"""What really happened on a past day (or over a past period). A plain lookup: no model is involved."""
from __future__ import annotations
import calendar, re
from functools import lru_cache
import numpy as np
import pandas as pd
from core import data, events as E, files, live

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m} | {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m} | {"sept": 9}
_M = "|".join(sorted(MONTHS, key=len, reverse=True))


def dates(q: str, today: pd.Timestamp, past: bool = False) -> list[tuple[pd.Timestamp, str]]:
    """Dates written in the text, as (date, 'day' or 'month'). Without a year, the next such date is meant, or the last one if `past`."""
    out = []

    def add(y, m, d, at):
        if not 1 <= m <= 12:
            return
        if y is None:
            y = today.year; t = pd.Timestamp(y, m, min(d or 1, calendar.monthrange(y, m)[1]))
            if past and t > today: y -= 1
            if not past and (t < today if d else m < today.month): y += 1
        last = calendar.monthrange(y, m)[1]
        if d is None or 1 <= d <= 31:
            out.append((at, pd.Timestamp(y, m, min(d or 1, last)), "day" if d else "month"))

    def take(rx, f):
        nonlocal q
        for x in list(re.finditer(rx, q, re.I)):
            f(x); q = q[:x.start()] + " " * (x.end() - x.start()) + q[x.end():]

    n = lambda v: int(v) if v else None
    take(r"\b((?:19|20)\d\d)[-/.](\d{1,2})[-/.](\d{1,2})\b", lambda x: add(n(x[1]), n(x[2]), n(x[3]), x.start()))
    take(r"\b(\d{1,2})[-/.](\d{1,2})[-/.]((?:19|20)\d\d)\b", lambda x: add(n(x[3]), n(x[2]), n(x[1]), x.start()))
    take(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[\s-]+(?:of\s+)?({_M})\b\.?[\s,-]*((?:19|20)\d\d)?\b", lambda x: add(n(x[3]), MONTHS[x[2].lower()], n(x[1]), x.start()))
    take(rf"\b({_M})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b[\s,]*((?:19|20)\d\d)?", lambda x: add(n(x[3]), MONTHS[x[1].lower()], n(x[2]), x.start()))
    take(rf"\b({_M})\b\.?[\s,-]*((?:19|20)\d\d)\b", lambda x: add(n(x[2]), MONTHS[x[1].lower()], None, x.start()))
    take(rf"\b(?:in|by|until|till|before|during|for|end of)\s+({_M})\b", lambda x: add(None, MONTHS[x[1].lower()], None, x.start()))
    if x := re.search(r"\byesterday\b", q, re.I):
        out.append((x.start(), today - pd.Timedelta(days=1), "day"))
    return [(d, k) for _, d, k in sorted(out, key=lambda v: v[0])]


def _nifty(a, b):
    s = data.macro()["Nifty 50"].dropna(); u, v = s.loc[:a], s.loc[:b]
    return None if not len(u) or (a - u.index[-1]).days > 5 else 100 * (v.iloc[-1] / u.iloc[-1] - 1)


@lru_cache(1)
def _closed() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.read_csv(data.DATA / "closed_days.csv", parse_dates=["Date"]).Date)


def hist(ticker: str) -> pd.DataFrame:
    """Every trading day on record, without the copied prices Yahoo shows for market holidays."""
    h = data.history(ticker); h = h[h.Close > 0]
    return h[~(h.index.isin(_closed()) & (h.Volume == 0) & (h.High == h.Low))]


def daily(ticker: str, a=None, b=None) -> pd.DataFrame:
    """One row per trading day, with the change from the day before."""
    h = hist(ticker); x = h[["Open", "High", "Low", "Close", "Volume"]].copy(); x["Change %"] = 100 * h.Close.pct_change(fill_method=None)
    for c in ("Dividends", "Stock Splits"):
        x[c] = h[c].fillna(0) if c in h else 0.
    x = x.loc[a:b]
    if not len(x):
        raise ValueError(f"There are no recorded prices in that period. Records run from {h.index[0]:%d %b %Y} to {h.index[-1]:%d %b %Y}.")
    return x


def csv(ticker: str) -> bytes:
    return daily(ticker).round({"Open": 2, "High": 2, "Low": 2, "Close": 2, "Change %": 2}).to_csv(date_format="%Y-%m-%d").encode("utf-8")


def _events(ticker: str, market: bool = True) -> pd.DataFrame:
    """Known events for a stock, with those from any documents supplied about it."""
    e = E.events(); e = e[(e.ticker == ticker) | (market & (e.scope == "market"))]; f = files.events(ticker)
    return (pd.concat([e[["date", "title", "what_happened"]], f]) if len(f) else e).sort_values("date", kind="stable")


def full(ticker: str) -> dict:
    """The whole recorded history of a company in summary."""
    h, x, c = hist(ticker), daily(ticker), data.companies().loc[ticker]
    last = h.Close.groupby(h.index.year).last(); base = last.shift().fillna(h.Close.iloc[0]); ch = x["Change %"].dropna()
    e = _events(ticker, market=False); e = e[e.date <= data.CUTOFF]; s = x[x["Stock Splits"] > 0]["Stock Splits"]; v = x[x.Dividends > 0].Dividends
    g = h.groupby(h.index.year)
    return {"ticker": ticker, "listed": pd.to_datetime(c.Listed, format="%d-%b-%Y", errors="coerce"), "industry": c.Industry if isinstance(c.Industry, str) else None, "first": h.index[0], "last": h.index[-1], "days": len(h), "first_close": float(h.Close.iloc[0]), "last_close": float(h.Close.iloc[-1]),
            "high": float(h.High.max()), "high_date": h.High.idxmax(), "low": float(h.Low[h.Low > 0].min()), "low_date": h.Low[h.Low > 0].idxmin(),
            "best": (ch.idxmax(), float(ch.max())) if len(ch) else None, "worst": (ch.idxmin(), float(ch.min())) if len(ch) else None,
            "years": [{"year": int(y), "close": float(last[y]), "change": 100 * float(last[y] / base[y] - 1), "high": float(g.High.max()[y]), "low": float(g.Low.min()[y])} for y in last.index],
            "splits": [(d, float(k)) for d, k in s.items()], "dividends": len(v), "last_dividend": (v.index[-1], float(v.iloc[-1])) if len(v) else None,
            "events": [{"date": i.date, "title": i.title, "what": i.what_happened} for i in e.itertuples()],
            **({"quarters": q.drop(columns=["known"]).astype(object).where(q.drop(columns=["known"]).notna(), None).to_dict("records")} if (q := files.quarters(ticker)) is not None else {})}


def day(ticker: str, when) -> dict:
    """The recorded figures for one day. If the market was closed, the last trading day before it."""
    when = pd.Timestamp(when).normalize(); h = hist(ticker)
    if when < h.index[0]:
        raise ValueError(f"There are no prices that early. The first recorded day is {h.index[0]:%d %b %Y}.")
    out = {"ticker": ticker, "asked": when, "after_cutoff": False}
    if when > data.CUTOFF and files.has(ticker):
        raise ValueError(files.STOP)
    if when > data.CUTOFF:
        s = live.since_cutoff(ticker).loc[:when]
        if len(s):      # only closing prices are fetched after the cut-off
            prev = s.iloc[-2] if len(s) > 1 else h.Close.iloc[-1]
            return out | {"date": s.index[-1], "close": float(s.iloc[-1]), "previous_close": float(prev), "change": 100 * float(s.iloc[-1] / prev - 1), "after_cutoff": True, "events": [], "shock": False}
    i = int(h.index.searchsorted(when, side="right")) - 1; r = h.iloc[i]; d = h.index[i]
    out |= {"date": d, "open": float(r.Open), "high": float(r.High), "low": float(r.Low), "close": float(r.Close), "volume": float(r.Volume),
            "dividend": float(r.get("Dividends", 0) or 0), "split": float(r.get("Stock Splits", 0) or 0), "previous_close": None, "change": None, "nifty": None, "usual_volume": None}
    if i:
        p = h.Close.iloc[i - 1]; out |= {"previous_close": float(p), "change": 100 * float(r.Close / p - 1), "nifty": _nifty(h.index[i - 1], d)}
        v = h.Volume.iloc[max(0, i - 63):i].median(); out["usual_volume"] = float(v) if v > 0 else None
    out["later_split"] = bool((h["Stock Splits"].iloc[i + 1:].fillna(0) > 0).any()) if "Stock Splits" in h else False
    e = _events(ticker); e = e[(e.date <= d) & (e.date >= d - pd.Timedelta(days=7))]
    out["events"] = [{"date": x.date, "title": x.title, "what": x.what_happened} for x in e.itertuples()]
    s = E.shocks(); out["shock"] = bool(((s.Ticker == ticker) & (s.Date == d)).any())
    return out


def period(ticker: str, a, b) -> dict:
    """First and last close, extremes and volume between two past dates."""
    a, b = pd.Timestamp(a), min(pd.Timestamp(b), data.CUTOFF); h = hist(ticker); x = h.loc[a:b]
    if not len(x):
        raise ValueError(f"There are no recorded prices in that period. Records run from {h.index[0]:%d %b %Y} to {h.index[-1]:%d %b %Y}.")
    before = h.loc[:x.index[0]].Close.iloc[:-1]; base = before.iloc[-1] if len(before) else x.Close.iloc[0]
    e = _events(ticker); e = e[(e.date >= a) & (e.date <= b)]; c = 100 * h.Close.pct_change(fill_method=None).loc[a:b].dropna()
    return {"events": [{"date": i.date, "title": i.title, "what": i.what_happened} for i in e.itertuples()], "biggest_fall": float(c.min()) if len(c) else None, "biggest_fall_date": c.idxmin() if len(c) else None,
            "biggest_rise": float(c.max()) if len(c) else None, "biggest_rise_date": c.idxmax() if len(c) else None, "ticker": ticker, "from": x.index[0], "to": x.index[-1], "days": len(x), "start_close": float(base), "end_close": float(x.Close.iloc[-1]), "change": 100 * float(x.Close.iloc[-1] / base - 1),
            "nifty": _nifty(before.index[-1] if len(before) else x.index[0], x.index[-1]), "high": float(x.High.max()), "high_date": x.High.idxmax(), "low": float(x.Low.min()), "low_date": x.Low.idxmin(), "average_volume": float(x.Volume.mean())}


MARK = "These are recorded figures, not a prediction."
rs = lambda v: f"₹{v:,.2f}"


def shares(v):
    return f"{v/1e7:,.2f} crore" if v >= 1e7 else f"{v/1e5:,.2f} lakh" if v >= 1e5 else f"{v:,.0f}"


def day_text(r: dict, name: str) -> str:
    out = f"**{name} on {r['date']:%A, %d %B %Y}**" + "\n\n"
    if r["date"] != r["asked"]:
        out += f"There is no record for {r['asked']:%d %B %Y}, probably because the market was closed, so this is the last trading day before it.\n\n"
    rows = [("Open", rs(r["open"])), ("High", rs(r["high"])), ("Low", rs(r["low"]))] if "open" in r else []
    rows.append(("Close", rs(r["close"])))
    if r["change"] is not None:
        rows += [("Previous close", rs(r["previous_close"])), ("Change from the previous close", f"{r['change']:+.2f}%")]
    if r.get("nifty") is not None:
        rows.append(("Nifty 50 that day", f"{r['nifty']:+.2f}%"))
    if "volume" in r:
        u = r["usual_volume"]; rows.append(("Shares traded", shares(r["volume"]) + (f" ({r['volume']/u:.1f} times the usual)" if u else "")))
    if r.get("volume") == 0: rows[-1] = ("Shares traded", "None recorded")
    if r.get("dividend"): rows.append(("Dividend", rs(r["dividend"]) + " a share"))
    if r.get("split"): rows.append(("Split or bonus", f"{r['split']:g} shares for each 1"))
    out += "| | |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    if r["events"]:
        out += "\n\nKnown events that day or in the week before:\n" + "\n".join(f"- **{e['title']}** ({e['date']:%d %b %Y}): {e['what']}" for e in r["events"])
        out += "\n\nThese happened around the same time. That does not prove they caused the move."
    elif r["shock"]:
        out += "\n\nThis was one of the stock's sudden moves that the market did not explain. Its cause is not recorded."
    elif not r["after_cutoff"]:
        out += "\n\nNo known event is recorded for that day or the week before."
    if r["change"] is not None and abs(r["change"]) > 45 and not r["events"]:
        out += "\n\nA move this large may be a data error or an unadjusted split."
    if r.get("later_split"): out += "\n\nPrices are adjusted for later splits and bonus issues, so they can be lower than the price quoted at the time."
    if r["after_cutoff"]: out += "\n\nThis is after the 30 October 2026 cut-off, so the models never learned from it. Only closing prices are fetched for these days."
    return out + "\n\n" + MARK


def period_text(r: dict, name: str) -> str:
    return (f"**{name}, {r['from']:%d %B %Y} to {r['to']:%d %B %Y}** ({r['days']} trading days)\n\n| | |\n|---|---|\n| Close before the period | {rs(r['start_close'])} |\n| Last close | {rs(r['end_close'])} |\n| Change | {r['change']:+.2f}% |\n" +
            (f"| Nifty 50 | {r['nifty']:+.2f}% |\n" if r["nifty"] is not None else "") + f"| Highest price | {rs(r['high'])} on {r['high_date']:%d %b %Y} |\n| Lowest price | {rs(r['low'])} on {r['low_date']:%d %b %Y} |\n| Average shares traded a day | {shares(r['average_volume'])} |\n\n"
            + ("Known events in this period:\n" + "\n".join(f"- **{e['title']}** ({e['date']:%d %b %Y}): {e['what']}" for e in r["events"]) + "\n\n" if r["events"] else "")
            + MARK + " Give a day for that day's full record, or ask for *daily prices* to list every day.")


ROWS = 31


def daily_text(ticker: str, a, b, name: str) -> str:
    x = daily(ticker, a, min(pd.Timestamp(b), data.CUTOFF)); n = len(x); y = x.tail(ROWS)
    return (f"**{name}: daily prices, {x.index[0]:%d %B %Y} to {x.index[-1]:%d %B %Y}** ({n:,} trading days)\n\n" + (f"The last {ROWS} days are shown. The download below has every day.\n\n" if n > ROWS else "") +
            "| Date | Open | High | Low | Close | Change | Shares traded |\n|---|---|---|---|---|---|---|\n" +
            "\n".join(f"| {d:%d %b %Y} | {r.Open:,.2f} | {r.High:,.2f} | {r.Low:,.2f} | {r.Close:,.2f} | " + ("–" if pd.isna(r["Change %"]) else f"{r['Change %']:+.2f}%") + f" | {shares(r.Volume).replace(' ', chr(160))} |" for d, r in y.iterrows()) + "\n\n" + MARK)


def full_text(r: dict, name: str) -> str:
    ys = r["years"]; rows = [("Records", f"{r['first']:%d %b %Y} to {r['last']:%d %b %Y}, {r['days']:,} trading days"), ("First close", rs(r["first_close"])), ("Last close", rs(r["last_close"])),
                             ("Highest price", f"{rs(r['high'])} on {r['high_date']:%d %b %Y}"), ("Lowest price", f"{rs(r['low'])} on {r['low_date']:%d %b %Y}")]
    if pd.notna(r["listed"]): rows.insert(0, ("Listed on the NSE", f"{r['listed']:%d %b %Y}"))
    for k, l in (("best", "Biggest one-day rise"), ("worst", "Biggest one-day fall")):
        if r[k] and (r[k][1] > 0) == (k == "best") and r[k][1]: rows.append((l, f"{r[k][1]:+.1f}% on {r[k][0]:%d %b %Y}"))
    if r["splits"]: rows.append(("Splits and bonus issues", ", ".join(f"{k:g} for 1 ({d:%b %Y})" for d, k in r["splits"][-6:])))
    if r["dividends"]: rows.append(("Dividends", f"{r['dividends']} recorded, the last {rs(r['last_dividend'][1])} a share on {r['last_dividend'][0]:%d %b %Y}"))
    out = f"**{name}: full history to {r['last']:%d %B %Y}**" + (f"\n\nIndustry: {r['industry']}" if r["industry"] else "") + "\n\n| | |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    out += "\n\n| Year | Year-end close | Change | High | Low |\n|---|---|---|---|---|\n" + "\n".join(f"| {y['year']}{' (part)' if y in (ys[0], ys[-1]) else ''} | {rs(y['close'])} | {y['change']:+.1f}% | {rs(y['high'])} | {rs(y['low'])} |" for y in ys[::-1])
    if r["events"]: out += "\n\nKnown company events:\n" + "\n".join(f"- **{e['title']}** ({e['date']:%d %b %Y}): {e['what']}" for e in r["events"])
    if r.get("quarters"):
        out += ("\n\nQuarterly results, from the supplied files (₹ billion):\n\n| Quarter | Net interest income | Net profit | Provisions | Loans | Deposits | Gross bad loans |\n|---|---|---|---|---|---|---|\n" +
                "\n".join(f"| {q['quarter']} | {q['nii_bn']:,.0f} | {q['net_profit_bn']:,.0f} | {q['provisions_bn']:,.0f} | {q['advances_bn']:,.0f} | {q['deposits_bn']:,.0f} | " + (f"{q['gross_npa_pct']:.2f}%" if q["gross_npa_pct"] else "not given") + " |" for q in r["quarters"][::-1]))
    return out + "\n\nPrices are adjusted for splits and bonus issues. Some older Yahoo Finance prices may be wrong, so check extreme values. The download below has every day.\n\n" + MARK
