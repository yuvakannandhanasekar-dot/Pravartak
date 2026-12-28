"""What a report the user added says that can move the forecast: a broker's 12-month target price and the growth in sales.

Both are read by rules, so the same report always gives the same figures, and both count for little, because that is what past data supports:
- A target is lowered by how far past targets missed, then weighed against the models' own growth estimate by how uncertain each one is.
- Sales growth above that of the typical company adds what it added in the past (build/growth_test.py). Profit growth added nothing, so it is not used.
A report that does not name the company on its first pages, or whose figures are old, changes nothing. No price after 30 October 2026 is used."""
from __future__ import annotations
import json
import re
from collections import Counter
from functools import lru_cache
import numpy as np
import pandas as pd
from core import data, files

CLIP = (-.5, 1.0)      # sales growth outside this counts as its edge, so one odd figure cannot move much
MISS, SPREAD, CASES = -.086, .214, 6      # how past 12-month targets did, from the six months of HDFC Bank reports the app has; no other company's old targets are at hand
TARGET_AGE, RESULT_AGE = pd.DateOffset(months=6), pd.DateOffset(months=15)      # older than this at the cut-off is out of date
FIT = (.6, 1.8)      # a target outside this range of the share price on its day is a misreading, or from before a share split
MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
FULL = re.compile(rf"\b{MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d\d)\b|\b(\d{{1,2}})(?:st|nd|rd|th)?[\s-]+{MON}\.?,?[\s-]+(20\d\d)\b", re.I)
TARGET = re.compile(r"(?<![a-z])(?:target price|price target|target|TP)(?:\s*\([^)\d]{0,12}\d{0,2}[^)\d]{0,12}\))?\s*(?:(?:of|at|is|to|:|=|-|–)\s*){0,2}(?:₹|`|Rs\.?|INR)\s*(\d[\d,]*(?:\.\d+)?)", re.I)
SALES = [re.compile(x, re.I) for x in (r"(?:total )?(?:revenue|income) from operations?\b", r"total (?:income(?!\s*tax)|revenues?)\b", r"(?:net )?(?:sales|revenues?|interest income)(?=\s*(?:\(|$))")]


def _period(h: str) -> pd.Timestamp | None:
    """The day a column of results ends, from its heading. A bare year means the financial year to March. Estimates have none."""
    h = h.strip()
    if re.search(r"\d\s?[EeFf]\b|estimate|budget", h): return None
    y = lambda v: int(v) + 2000 * (len(v) == 2)
    if m := re.search(r"\b(?:Q([1-4])\s*-?\s*FY|([1-4])Q\s*FY)\s*'?(20\d\d|\d\d)\b", h, re.I): q = int(m[1] or m[2]); return pd.Timestamp(y(m[3]) - (q < 4), (6, 9, 12, 3)[q - 1], 1) + pd.offsets.MonthEnd(0)
    if m := re.search(r"\b\d{1,2}[./-](\d{1,2})[./-](20\d\d|\d\d)\b", h): return pd.Timestamp(y(m[2]), int(m[1]), 1) + pd.offsets.MonthEnd(0) if 1 <= int(m[1]) <= 12 else None
    if m := re.search(rf"\b{MON}\b\.?[\s,'-]*(?:\d{{1,2}}(?:st|nd|rd|th)?[\s,]+)?(20\d\d|\d\d)\b", h, re.I): return pd.Timestamp(y(m[2]), MONTHS[m[1].lower()], 1) + pd.offsets.MonthEnd(0)
    if m := re.search(r"\b20(\d\d)\s*[-–/]\s*(?:20)?(\d\d)\b", h): return pd.Timestamp(2000 + int(m[2]), 3, 31) if int(m[2]) == int(m[1]) + 1 else None
    if m := re.fullmatch(r"(?:FY\s*'?)?(20\d\d)|FY\s*'?(\d\d)", h, re.I): return pd.Timestamp(y(m[1] or m[2]), 3, 31)
    return None


def _sales(rows: list[tuple[int, str]], by: pd.Timestamp) -> dict | None:
    """The newest period's sales against the same period a year before, from one row of one table."""
    found = []
    for n, (page, line) in enumerate(rows):
        label, _, rest = line.partition(": "); label = re.sub(r"^\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})[.)]\s*", "", label.strip(), flags=re.I); rank = next((i for i, r in enumerate(SALES) if r.match(label.strip())), None)
        if rank is None or rest.startswith("columns not identified"): continue
        v = {}
        for c in rest.split("; "):
            h, _, x = c.rpartition(" "); d = _period(h); x = x.replace(",", "").lstrip("₹")
            if d is not None and d <= by and re.fullmatch(r"\d+(?:\.\d+)?", x): v.setdefault(d, float(x))
        for d in sorted(v, reverse=True):
            if (b := v.get(d - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0))) and v[d]:
                found.append((-d.value, rank, n, {"ended": str(d.date()), "label": label.strip()[:60], "now": v[d], "before": b, "growth": v[d] / b - 1, "page": page})); break
    return min(found, key=lambda f: f[:3])[3] if found else None


def read(ticker: str, date, pages: list[tuple[int, str]], rows: list[tuple[int, str]]) -> dict:
    """What one report says. `pages` is the text of its first pages, `rows` are its rows of figures, both with page numbers."""
    date = pd.Timestamp(date); first = [(n, re.sub(r"\s+", " ", files.RUPEE.sub("₹", t))) for n, t in pages if n <= 5]; text = " ".join(t for _, t in first)
    w = [x for x in re.findall(r"[a-z0-9]+", data.companies().Name[ticker].lower()) if x not in ("limited", "ltd", "the", "and", "of")][:2]
    own = bool(re.search(r"\b" + r"\W+(?:and\W+)?".join(map(re.escape, w)) + r"\b", text.lower())) or len(ticker) > 7 and bool(re.search(rf"\b{re.escape(ticker[:-3])}\b", text))
    days = []
    for m in FULL.finditer(" ".join(t for n, t in first if n == 1)):
        try: days.append(pd.Timestamp(int(m[3] or m[6]), MONTHS[(m[1] or m[5]).lower()], int(m[2] or m[4])))
        except ValueError: pass
    printed = max((d for d in days if d <= date), default=None)
    hits = [(float(m[1].replace(",", "")), n) for n, t in first for m in TARGET.finditer(t) if not re.search(r"\b(?:earlier|previous|old|prior|from)\W*$", t[:m.start()][-14:], re.I)]; best = Counter(v for v, _ in hits).most_common(1)
    return {"own": own, "printed": str(printed.date()) if printed is not None else None, "target": {"price": best[0][0], "page": next(n for v, n in hits if v == best[0][0])} if best else None, "sales": _sales(rows, date)}


@lru_cache(8)
def _found(ticker: str, changed: int) -> dict:
    """Reports added before this existed kept no reading, so theirs is made from their stored passages."""
    D = files._held(ticker); out = {}
    for d in D["documents"]:
        P = [p for p in D["passages"] if p["file"] == d["id"]] if "says" not in d else []
        out[d["id"]] = d.get("says") or read(ticker, d["date"], [(p["page"], p["text"]) for p in P if p["page"] <= 5], [(p["page"], l) for p in P if p["kind"] == "table" for l in p["text"].splitlines()])
    return out


def _judge(ticker: str) -> list[dict]:
    from core import record
    f = files._dir(ticker) / "added.json"
    if not f.exists(): return []
    S = _found(ticker, f.stat().st_mtime_ns); out = []; known = files.targets(ticker)
    for d in files.documents(ticker):
        s = S[d["id"]]; r = {"id": d["id"], "title": d["title"], "on": d.get("forecast", True), "own": s["own"], "target": None, "sales": None, "notes": []}; out.append(r)
        if d.get("about"):
            r["own"] = False; r["notes"].append(f"It is about {d['about']}, not {data.companies().Name[ticker]} itself, so its figures are not used."); continue
        if pd.Timestamp(d["date"]) > data.CUTOFF:
            r["notes"].append(f"It is dated {pd.Timestamp(d['date']):%d %B %Y}, after 30 October 2026, so the forecast does not use it."); continue
        if not s["own"]:
            r["notes"].append(f"{data.companies().Name[ticker]} is not named on its first pages, so its figures may be another company's."); continue
        when = pd.Timestamp(d["date"]); p = pd.Timestamp(s["printed"]) if s["printed"] else None
        if p is not None and when - p > pd.Timedelta(days=45): when = p
        if t := s["target"]:
            h = record.hist(ticker).Close.loc[:min(when, data.CUTOFF)]
            if when < data.CUTOFF - TARGET_AGE: r["notes"].append(f"Its target of ₹{t['price']:,.0f} is from {when:%d %B %Y}, more than six months before 30 October 2026.")
            elif not len(h) or not FIT[0] <= t["price"] / h.iloc[-1] <= FIT[1]: r["notes"].append(f"Its target of ₹{t['price']:,.0f} does not fit the share price on its day, so it may be a misreading.")
            elif known is not None and ((known.target == t["price"]) & ((known.date - when).abs() < pd.Timedelta(days=15))).any(): r["notes"].append(f"Its target of ₹{t['price']:,.0f} is already counted, from the supplied files.")
            else: r["target"] = t | {"date": when}
        if g := s["sales"]:
            if pd.Timestamp(g["ended"]) < data.CUTOFF - RESULT_AGE: r["notes"].append(f"Its results end on {pd.Timestamp(g['ended']):%d %B %Y}, which is out of date.")
            else: r["sales"] = g
        if not (s["target"] or s["sales"]): r["notes"].append("No target price or yearly change in sales was found in it.")
    newest = max((r["sales"]["ended"] for r in out if r["on"] and r["sales"]), default=None)
    for r in out:
        if r["on"] and r["sales"] and r["sales"]["ended"] < newest: r["notes"].append("A newer report's sales figures are used instead."); r["sales"] = None
    seen = False
    for r in out:      # two reports with the same period's results count once
        if r["on"] and r["sales"]:
            if seen: r["notes"].append("Another report gives sales for the same period, and only one is counted."); r["sales"] = None
            seen = True
    return out


def reports(ticker: str) -> list[dict]:
    """Every added report: whether it is switched on, what is used from it, and why the rest is not."""
    return _judge(ticker)


def state(ticker: str) -> str:
    """Changes whenever the reports do, so that a stored forecast is not shown after they changed."""
    f = files._dir(ticker) / "added.json"; return str(f.stat().st_mtime_ns) if f.exists() else ""


@lru_cache(1)
def link() -> dict: return json.loads((data.DATA / "growth_test.json").read_text())["252"]


def targets(ticker: str) -> tuple: return tuple((str(r["target"]["date"].date()), r["title"], r["target"]["price"]) for r in _judge(ticker) if r["on"] and r["target"])


def view(ticker: str) -> dict | None:
    """The change in assumed yearly growth from the added reports, for the first 12 months. None if they change nothing."""
    from core import service as S
    from core.models import TAU
    R = [r for r in _judge(ticker) if r["on"] and (r["target"] or r["sales"])]
    if not R: return None
    p = S.params(ticker); T = [r for r in R if r["target"]] if not files.has(ticker) else []; v = {"reports": R, "targets": T, "sales": next((r for r in R if r["sales"]), None), "by_target": 0.0, "by_sales": 0.0, "weight": 0.0}
    if T:
        spread = max(SPREAD, p.sigma); own = TAU ** 2 * (1 - p.weight); v["weight"] = own / (own + spread ** 2 * (1 + 1 / CASES))
        v["by_target"] = float(v["weight"] * (np.mean([np.log(r["target"]["price"] / p.s0) for r in T]) + MISS - p.mu_log))
    if v["sales"]: k = link(); v["by_sales"] = float(k["sales_slope"] * (np.clip(v["sales"]["sales"]["growth"], *CLIP) - k["typical_growth"]))
    if not T and not v["sales"]: return None
    base = files.view(ticker, targets(ticker))["after"] if files.has(ticker) else p.mu_log
    return v | {"shift": v["by_target"] + v["by_sales"], "before": base, "after": base + v["by_target"] + v["by_sales"]}


def text(v: dict) -> str:
    """One paragraph on what the added reports do to a forecast."""
    pc = lambda x: f"{100 * x:+.1f}%"; out = []
    if v["targets"]: out.append("target prices of " + " and ".join(f"₹{r['target']['price']:,.0f} ({r['title']}, page {r['target']['page']})" for r in v["targets"]) + f", which get {100 * v['weight']:.0f}% of the weight because past targets were often wrong, add {100 * v['by_target']:+.2f} points")
    if r := v["sales"]: g = r["sales"]; out.append(f"sales growth of {pc(g['growth'])} in the period to {pd.Timestamp(g['ended']):%d %B %Y} ({r['title']}, page {g['page']}), against about {100 * link()['typical_growth']:.0f}% at a typical company, adds {100 * v['by_sales']:+.2f} points")
    return "Reports the user added change assumed growth from " + f"{100 * v['before']:+.2f}% to {100 * v['after']:+.2f}% a year, for the first 12 months: " + "; ".join(out) + "."
