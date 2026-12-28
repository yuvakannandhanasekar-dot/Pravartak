"""Stock information read from the web while a question is being answered. The agent keeps what it read in the vector database (core/vectors.py).

Only the sources below are ever opened, and an item is kept only if it is about the NSE-listed company asked about (or, for market questions, about shares).
Headlines and the summaries that publishers put in their feeds are read, not whole articles."""
from __future__ import annotations
import html, re, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from core import data
from core.company import money, quarter_name, year_name

ON = False      # whether the assistant reads the web unless told otherwise. True brings it back: Web is then selected on the Assistant page, and the other two modes read headlines again.
OFF = "Web access is switched off for the assistant, so there are no news headlines."

HOSTS = {"news.google.com": "Google News", "nsearchives.nseindia.com": "NSE", "feeds.finance.yahoo.com": "Yahoo Finance", "economictimes.indiatimes.com": "The Economic Times", "www.livemint.com": "Mint", "www.thehindubusinessline.com": "BusinessLine"}
NSE = "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml"
MARKET = ["https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms", "https://www.livemint.com/rss/markets", "https://www.thehindubusinessline.com/markets/stock-markets/feeder/default.rss"]
KEEP = 600      # seconds that a page is reused before it is read again
SHARES = re.compile(r"\b(?:stocks?|shares?|nifty|sensex|nse|bse|ipo|equit(?:y|ies)|smallcaps?|midcaps?|d-street|dalal street|brokerages?)\b", re.I)


def _clean(s: str, n: int = 600) -> str:
    s = re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(s or ""))); return re.sub(r"[\x00-\x1f\s]+", " ", s).strip()[:n]


@lru_cache(64)
def _get(url: str, bucket: int) -> bytes:
    if urllib.parse.urlsplit(url).scheme != "https" or urllib.parse.urlsplit(url).hostname not in HOSTS: raise ValueError("That address is not one of the allowed sources.")
    for last in (False, True):      # a feed that fails once is asked once more
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=8) as r: return r.read(6_000_000)
        except OSError:
            if last: raise


def _feed(url: str) -> list[dict]:
    out, now = [], pd.Timestamp.now(); host = HOSTS[urllib.parse.urlsplit(url).hostname]
    for it in ET.fromstring(_get(url, int(time.time() // KEEP))).iter("item"):
        d = pd.to_datetime(it.findtext("pubDate"), utc=True, errors="coerce", format="mixed"); link = (it.findtext("link") or "").strip(); src = it.findtext("source")
        t, x = _clean(it.findtext("title"), 220), _clean(it.findtext("description"))
        if src: t = t.removesuffix(f" - {src}"); x = ""      # Google's description only repeats the title
        out.append({"title": t, "text": x or t, "publisher": _clean(src, 60) or host, "url": link if link.startswith("https://") else "", "date": None if pd.isna(d) else d.tz_localize(None), "retrieved": now, "kind": "news"})
    return out


@lru_cache(4096)
def names(t: str) -> tuple:
    """Ways a headline may refer to a company."""
    from core import service
    full = re.sub(r"\s*\b(?:limited|ltd\.?)\s*$", "", data.companies().Name[t], flags=re.I).strip(" .()"); first = full.split()[0]; n = {full}
    if len(first) >= 5 and _firsts().get(first.lower(), 0) == 1: n.add(first)
    if len(full.split()) > 2 and _pairs().get(" ".join(full.split()[:2]).lower(), 0) == 1: n.add(" ".join(full.split()[:2]))
    return tuple(n | {a for a, x in service.ALIAS.items() if x == t and len(a) > 2} | ({t[:-3]} if len(t) > 5 else set()))


@lru_cache(1)
def _firsts() -> dict: return data.companies().Name.str.split().str[0].str.lower().value_counts().to_dict()


@lru_cache(1)
def _pairs() -> dict: return data.companies().Name.str.split().str[:2].str.join(" ").str.lower().value_counts().to_dict()


def mentions(t: str, text: str) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text, 0 if n == t[:-3] else re.I) for n in names(t))


def _news(t: str, terms: list[str], until) -> list[dict]:
    name = names_first(t); when = "when:45d" if until is None else f"after:{until - pd.Timedelta(days=90):%Y-%m-%d} before:{until + pd.Timedelta(days=1):%Y-%m-%d}"
    q = [f'"{name}" share {when}'] + ([f'"{name}" {" ".join(terms[:4])} {"" if until is None else when}'] if terms else []); out = []
    for i, x in enumerate(q):
        out += [p for p in _feed("https://news.google.com/rss/search?hl=en-IN&gl=IN&ceid=IN:en&q=" + urllib.parse.quote(x.strip()))[:40]]
    return out


def names_first(t: str) -> str:
    return re.sub(r"\s*\b(?:limited|ltd\.?)\s*$", "", data.companies().Name[t], flags=re.I).strip()


def _nse(t: str) -> list[dict]:
    key = lambda s: re.sub(r"[^a-z0-9]", "", re.sub(r"\b(?:limited|ltd)\b", "", s.lower())); own = key(data.companies().Name[t])
    return [p | {"title": "Announcement to the exchange: " + (p["text"].split("|SUBJECT:")[-1].strip() if "|SUBJECT:" in p["text"] else p["title"]), "text": p["text"].split("|SUBJECT:")[0], "publisher": "NSE announcements", "kind": "filing"} for p in _feed(NSE) if key(p["title"]) == own]


@lru_cache(64)
def _yahoo(t: str, bucket: int):
    import yfinance as yf
    y = yf.Ticker(t); get = lambda f: _quiet(f)
    with ThreadPoolExecutor(4) as ex:
        a, b, c, d = ex.submit(get, lambda: y.info), ex.submit(get, lambda: y.quarterly_income_stmt), ex.submit(get, lambda: y.income_stmt), ex.submit(get, lambda: y.history(period="max", auto_adjust=False))
    h = d.result()
    if h is not None and len(h): h.index = h.index.tz_localize(None).normalize()
    return a.result() or {}, b.result(), c.result(), h, pd.Timestamp.now()


def _quiet(f):
    try: return f()
    except Exception: return None


def _facts(t: str, dates: list, until) -> list[dict]:
    """Figures from the company's pages on Yahoo Finance."""
    i, Q, Y, h, now = _yahoo(t, int(time.time() // KEEP)); base = f"https://finance.yahoo.com/quote/{t}/"; out = []; name = names_first(t); cur = i.get("financialCurrency") or "INR"
    def put(kind, title, rows, page="", date=None):
        rows = [r for r in rows if r]
        if rows: out.append({"title": f"{name}: {title}", "text": "\n".join(rows), "publisher": "Yahoo Finance", "url": base + page, "date": date, "retrieved": now, "kind": kind})
    n = lambda k: i[k] if isinstance(i.get(k), (int, float)) and np.isfinite(i[k]) else None
    if h is not None and len(h):
        h = h[h.Close.notna()]; h = h[h.index <= until] if until is not None else h
    if h is not None and len(h):
        c, last = h.Close, h.index[-1]; ago = lambda **k: (lambda s: float(s.iloc[-1]) if len(s) else None)(c[c.index <= last - pd.DateOffset(**k)]); y = h[h.index > last - pd.DateOffset(years=1)]
        prev = float(c.iloc[-2]) if len(c) > 1 else None; v = float(c.iloc[-1]); ch = lambda a: f"{100 * (v / a - 1):+.1f}% (from ₹{a:,.2f})"
        put("price", "share price", [f"Latest price on {last:%d %B %Y}: ₹{v:,.2f}" + (f", {'up' if v >= prev else 'down'} {abs(100 * (v / prev - 1)):.2f}% from the previous close of ₹{prev:,.2f}" if prev else ""), f"That day: open ₹{h.Open.iloc[-1]:,.2f}, high ₹{h.High.iloc[-1]:,.2f}, low ₹{h.Low.iloc[-1]:,.2f}, shares traded {h.Volume.iloc[-1]:,.0f}",
                                      f"52-week high ₹{y.High.max():,.2f} on {y.High.idxmax():%d %B %Y}; 52-week low ₹{y.Low.min():,.2f} on {y.Low.idxmin():%d %B %Y}", *(f"Change over {w}: {ch(a)}" for w, k in (("1 month", {"months": 1}), ("6 months", {"months": 6}), ("1 year", {"years": 1}), ("5 years", {"years": 5})) if (a := ago(**k)))], "history/", last)
        for d, unit in dates[:3]:
            if unit == "year": s = h[h.index.year == d.year]
            elif unit == "month": s = h[(h.index.year == d.year) & (h.index.month == d.month)]
            else:
                s = h[h.index <= d].tail(1)
                if len(s) and (d - s.index[0]).days < 8 and d <= last: r = s.iloc[0]; put("dated", f"price on {s.index[0]:%d %B %Y}", [("" if s.index[0] == d else f"{d:%d %B %Y} was not a trading day, so this is the last one before it. ") + f"{s.index[0]:%d %B %Y}: open ₹{r.Open:,.2f}, high ₹{r.High:,.2f}, low ₹{r.Low:,.2f}, close ₹{r.Close:,.2f}, shares traded {r.Volume:,.0f} (adjusted for later splits)"], "history/", s.index[0])
                continue
            if len(s): put("dated", f"price in {d:%Y}" if unit == "year" else f"price in {d:%B %Y}", [f"First close ₹{s.Close.iloc[0]:,.2f} on {s.index[0]:%d %B %Y}, last close ₹{s.Close.iloc[-1]:,.2f} on {s.index[-1]:%d %B %Y}, change {100 * (s.Close.iloc[-1] / s.Close.iloc[0] - 1):+.1f}%; high ₹{s.High.max():,.2f}, low ₹{s.Low.min():,.2f} (adjusted for later splits)"], "history/", s.index[-1])
        if "Dividends" in h and (dv := h.Dividends[h.Dividends > 0]).size: put("dividend", "dividends", [f"{k:%d %B %Y}: ₹{x:,.2f} a share" for k, x in dv.iloc[::-1][:6].items()], "history/", dv.index[-1])
        if "Stock Splits" in h and (sp := h["Stock Splits"][h["Stock Splits"] > 0]).size: put("split", "splits and bonus issues", [f"{k:%d %B %Y}: {x:g} for 1" for k, x in sp.iloc[::-1][:6].items()], "history/", sp.index[-1])
    for F, title, label in ((Q, "quarterly results", quarter_name), (Y, "yearly results", year_name)):
        if F is None or not len(F) or "Net Income" not in F.index: continue
        rows = []
        for e in list(F.columns)[:5]:
            if until is not None and e > until - pd.Timedelta(days=13): continue
            g = lambda k: float(F.loc[k, e]) if k in F.index and pd.notna(F.loc[k, e]) else None; p, r = g("Net Income"), g("Total Revenue")
            if p is not None: rows.append(f"{label(pd.Timestamp(e))}: " + (f"revenue {money(r, cur)}; " if r else "") + f"net {'loss' if p < 0 else 'profit'} {money(abs(p), cur)}")
        put("results", title, rows, "financials/")
    if until is None and i:      # these are today's figures, so they cannot be cut at an earlier date
        f = lambda k, s, m=1: s.format(n(k) * m) if n(k) is not None else ""
        put("value", "valuation and finances", [f"Market value ₹{n('marketCap') / 1e7:,.0f} crore" if n("marketCap") else "", f("trailingPE", "Price to earnings, past year: {:.1f} times"), f("forwardPE", "Price to earnings on analysts' estimates: {:.1f} times"), f("priceToBook", "Price to book value: {:.2f} times"), f("trailingEps", "Earnings per share, past year: {:,.2f}"),
                                               f("returnOnEquity", "Return on equity: {:.1f}%", 100), f("profitMargins", "Net margin: {:.1f}%", 100), f"Total debt {money(n('totalDebt'), cur)}" if n("totalDebt") else "", f"Total cash {money(n('totalCash'), cur)}" if n("totalCash") else ""], "key-statistics/", now.normalize())
        put("analysts", "analysts' targets", [f("targetMeanPrice", "Average 12-month target of analysts: ₹{:,.2f}"), f("targetLowPrice", "Lowest target: ₹{:,.2f}"), f("targetHighPrice", "Highest target: ₹{:,.2f}"), f("numberOfAnalystOpinions", "Number of analysts: {:.0f}")] if n("targetMeanPrice") else [], "analysis/", now.normalize())
        s = i.get("longBusinessSummary"); o = [f"{re.sub(r' +', ' ', x['name'])}: {x['title']}" for x in i.get("companyOfficers", [])[:10] if x.get("name") and x.get("title")]
        put("about", "what the company does", [_clean(s, 1800) if s else "", "Industry: " + ", ".join(x for x in (i.get("sector"), i.get("industry")) if x) if i.get("sector") else "", f"Head office: {i['city']}" if i.get("city") else "", f("fullTimeEmployees", "Full-time employees: {:,.0f}")], "profile/", now.normalize())
        put("people", "senior people", o, "profile/", now.normalize())
        put("owners", "ownership", [f("heldPercentInsiders", "Held by insiders, mostly the promoters: {:.1f}%", 100), f("heldPercentInstitutions", "Held by institutions: {:.1f}%", 100)], "holders/", now.normalize())
    return out


def about(t: str, terms: list[str] = [], dates: list = [], until=None) -> tuple[list[dict], list[str]]:
    """Everything the allowed sources say about one listed company, and the names of sources that could not be read."""
    jobs = {"Yahoo Finance": lambda: _facts(t, dates, until), "Google News": lambda: _news(t, terms, until), "NSE announcements": lambda: _nse(t), "Yahoo Finance news": lambda: _feed(f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={urllib.parse.quote(t)}&region=IN&lang=en-IN"),
            **{HOSTS[urllib.parse.urlsplit(u).hostname]: (lambda u=u: _feed(u)) for u in MARKET}}
    got, failed, seen = [], [], set()
    with ThreadPoolExecutor(len(jobs)) as ex: done = {k: ex.submit(f) for k, f in jobs.items()}
    for k, f in done.items():
        try: L = f.result()
        except Exception: failed.append(k); continue
        for p in L:
            if p["kind"] == "news" and not mentions(t, p["title"] + " " + p["text"]): continue
            if until is not None and p["kind"] in ("news", "filing") and (p["date"] is None or p["date"].normalize() > until): continue
            if (key := re.sub(r"\W", "", p["title"].lower())[:70]) in seen: continue
            seen.add(key); got.append(p | {"origin": "web"})
    return got, failed


def market(terms: list[str]) -> tuple[list[dict], list[str]]:
    """News about shares in general, for questions that name no company."""
    got, failed, seen = [], [], set(); U = MARKET + ["https://news.google.com/rss/search?hl=en-IN&gl=IN&ceid=IN:en&q=" + urllib.parse.quote(f"NSE stocks {' '.join(terms[:4])} when:14d")]
    with ThreadPoolExecutor(len(U)) as ex: done = [(u, ex.submit(_feed, u)) for u in U]
    for u, f in done:
        try: L = f.result()
        except Exception: failed.append(HOSTS[urllib.parse.urlsplit(u).hostname]); continue
        for p in L:
            key = re.sub(r"\W", "", p["title"].lower())[:70]
            if SHARES.search(p["title"] + " " + p["text"]) and key not in seen: seen.add(key); got.append(p | {"origin": "web"})
    return got, failed
