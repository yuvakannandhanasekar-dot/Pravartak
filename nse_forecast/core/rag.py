"""Search over everything the app holds about every stock, for the assistant (retrieval-augmented generation).

1. Library: each stock's business description, accounts, people, owners, price history, events and shocks are written out as short passages with a source.
   Reports the user added, and HDFC Bank's supplied files, are searched with them (core/files.py).
2. Search: `search` finds the best passages about one stock; `companies` searches what every company does.
3. Answer: the passages go to the language model with the question, or are shown as they are in basic mode.

It matches words and a list of synonyms, not meanings. Nothing here reaches the price forecasts."""
from __future__ import annotations
import json, math, os, re
from collections import Counter
from functools import lru_cache
import numpy as np
import pandas as pd
from core import company, data, events, files, record

STORE = data.DATA / "company_words.json"
ALIKE = [{"solar", "photovoltaic"}, {"panel", "modul"}, {"medicin", "drug", "pharmaceutical", "tablet"}, {"phon", "smartphon", "handset"}, {"chip", "semiconductor"}, {"plan", "aircraft", "aerospac"}, {"cloth", "apparel", "garment"}, {"sho", "footwear"}, {"alcohol", "liquor", "spirit", "whisky"},
         {"car", "automobil", "passenger"}, {"bik", "motorcycl", "wheeler"}, {"tyr", "tir"}, {"export", "overseas", "internationally"}, {"jewellery", "jewelry", "jeweller"}, {"train", "railway", "locomotiv", "rail"}, {"defenc", "defens", "military"}, {"ship", "vessel", "shipbuilding"}, {"movi", "film", "cinema"}, {"fertiliser", "fertilizer"}, {"aluminium", "aluminum"}]
ALIKE = {w: s for s in ALIKE for w in s}
NOISE = re.compile(r"\b(?:which|who|whose|what|where|when|does|do|did|is|are|has|have|had|can|any|there|list|show|find|name|give|tell|about|compan(?:y|ies)|stocks?|shares?|firms?|business(?:es)?|players?|india|indian|nse|listed|make|makes|making|makers?|manufactur\w*|produc(?:e|es|er|ers|ing)|sells?|selling|deals?|dealing|runs?|running|offers?|provides?|involved|work(?:s|ing)?|operat\w+|engaged|limited|ltd|main|big|large|many|much|also|other|ever|get|gets|use|uses|kind|type|sort|recorded)\b", re.I)
MARKET = re.compile(r"\b(?:which|what|list|show|find|name|any)\b.*\b(?:compan(?:y|ies)|stocks|firms|businesses|makers|manufacturers|producers|players)\b|\bwho (?:makes?|manufactures?|produces?|sells?|builds?|runs? (?:the )?(?:hospitals|hotels|airports?|ports?|schools|malls))\b|^\s*(?:compan(?:y|ies)|stocks|firms|makers|manufacturers) (?:that|who|which|making|in|with|of|selling|producing|running)\b", re.I)
FIGURE = re.compile(r"volatil|safest|riskiest|best|worst|\bbuy\b|\bsell\b|highest|lowest|biggest|largest|most|least|cheap|\brise|\bfall|gain|profitable|forecast|model|cover|price|do you (?:have|know)|can (?:you|i)\b|compar", re.I)


def _norm(s: str) -> list[str]:
    s = re.sub(r"\bEVs?\b", "electric vehicle", s)
    return [w[:-1] if w.endswith("e") and len(w) > 3 or re.fullmatch(r"\w\w[^sui]s", w) and w.isalpha() else w for w in files.words(s)]      # "tyre" and "tyres", "car" and "cars" become one word


def terms(q: str, ticker: str | None = None) -> list[str]:
    """The words of a question that say what to look for."""
    drop = set(_norm(data.companies().Name[ticker])) | {ticker[:-3].lower()} if ticker else set()
    return [w for w in dict.fromkeys(_norm(NOISE.sub(" ", q))) if w not in drop]


def _hit(w: str, d) -> float:
    return max(d.get(x, 0) for x in ALIKE.get(w, (w,)))


# ---------- one stock ----------

@lru_cache(256)
def library(t: str) -> list[dict]:
    """What the app holds about one stock, as passages. Nothing is dated after 30 October 2026, except who runs and owns the company."""
    out = []; pc = lambda v: "not known" if pd.isna(v) else f"{v:+.1f}%"
    def put(title, rows, source, n=4):
        rows = [x for x in rows if x]; out.extend({"title": title, "text": "\n".join(rows[i:i + n]), "source": source, "kind": "table" if len(rows) > 1 else "text"} for i in range(0, len(rows), n))
    if company.has(t):
        S = company.SOURCE; b = company.about(t, True); text = re.split(r"(?<=[a-z0-9)]\.) (?=[A-Z])|(?<=;) ", b[0]) if b else []; block = ""
        for s in text + [""]:
            if block and (not s or len(block) + len(s) > 500): put("Business", [block.strip()], S); block = ""
            block += " " + s
        put("Industry and offices", ["; ".join(b[1:])], S)
        for title, f in (("Quarterly results", company.quarterly), ("Yearly results", company.yearly), ("Balance sheet", company.balance), ("Cash flow", company.cash_flow), ("Valuation", company.valuation)): put(title, f(t), S, 5)
        if not files.has(t):      # for HDFC Bank nothing newer than the cut-off is used
            put("People", company.people(t), S); put("Ownership", company.owners(t), S)
    try:
        r = record.full(t); P = "Recorded prices, Yahoo Finance"
        put("Price history", [f"From {r['first']:%d %B %Y} to {r['last']:%d %B %Y}: highest close or price ₹{r['high']:,.2f} on {r['high_date']:%d %B %Y}, lowest ₹{r['low']:,.2f} on {r['low_date']:%d %B %Y}, adjusted for splits. {r['dividends']} dividends recorded."
                              + (" Splits or bonus issues: " + ", ".join(f"{k:g} for 1 on {d:%d %B %Y}" for d, k in r["splits"]) + "." if r["splits"] else "")], P)
        put("Price by year", [f"{y['year']}: closed at ₹{y['close']:,.2f}, change {pc(y['change'])}, high ₹{y['high']:,.2f}, low ₹{y['low']:,.2f}" for y in r["years"][::-1]], P, 40)
    except (ValueError, KeyError, IndexError):
        pass
    E = events.impacts(); E = E[(E.Ticker == t) & (E.date <= data.CUTOFF)].sort_values("date", ascending=False); own = E[E.scope != "market"]
    row = lambda e: f"{e.title}, {e.date:%d %B %Y}: {e.what_happened} The stock moved {pc(e.d1)} in one day and {pc(e.d5)} in five"
    for e in own.itertuples(): put(f"Company event ({e.category})", [row(e)], "The app's event list")
    f = files.events(t); put("Dated events", [f"{e.title}, {e.date:%d %B %Y}: {e.what_happened}" for e in f.itertuples()], "The supplied files", 1)
    put("Market events and this stock", [row(e) for e in E[E.scope == "market"].itertuples()], "The app's event list", 40)
    s = events.shocks(); s = s[(s.Ticker == t) & (s.Date <= data.CUTOFF)]; s = s.reindex(s.own_move.abs().sort_values(ascending=False).index).head(10)
    put("Largest one-day shocks", [f"{x.Date:%d %B %Y}: moved {pc(x.move)} while the Nifty 50 moved {pc(x.nifty)}; the cause is not recorded" for x in s.itertuples()], "Recorded prices, Yahoo Finance", 10)
    if t in _modelled() and (y := events.trend_2026(t)):
        put("2026 so far", [f"1 January to 30 October 2026: {pc(y['year'])}, {y['vs_nifty']:+.1f} points against the Nifty 50." + (f" Reason given in the trend report: {y['reason']}." if isinstance(y["reason"], str) else "")], "Recorded prices and the 2026 trend report")
    return out


@lru_cache(1)
def _modelled() -> frozenset:
    from core import service
    return frozenset(service.modelled().index)


@lru_cache(64)
def _index(t: str):
    D = [Counter(_norm(p["title"]) * 2 + _norm(p["text"])) for p in library(t)]; n = len(D); df = Counter(w for d in D for w in d)
    return D, {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}, np.array([sum(d.values()) for d in D], float).clip(1)


def search(q: str, t: str, k: int = 4) -> list[dict]:
    """The best passages about one stock from the app's own records, each holding at least 60% of what the question asks about."""
    w = terms(q, t)
    if not w or not library(t): return []
    D, idf, size = _index(t); size = size / size.mean(); out = []
    for i, d in enumerate(D):
        c = [_hit(x, d) for x in w]
        if sum(x > 0 for x in c) >= .6 * len(w):
            out.append((sum((max(idf.get(y, 0) for y in ALIKE.get(x, (x,))) + .1) * n * 2.2 / (n + 1.2 * (.4 + .6 * size[i])) for x, n in zip(w, c)), i))
    out.sort(key=lambda x: (-x[0], x[1])); best = []
    for s, i in out[:k]:
        p = library(t)[i]; L = p["text"].splitlines()
        if len(L) > 5:      # only the rows that the question is about
            n = [sum(_hit(x, Counter(_norm(r))) > 0 for x in w) for r in L]; L = [r for r, m in zip(L, n) if m and m == max(n)][:6] or L[:6]
        best.append(p | {"text": "\n".join(L), "score": round(s, 2)})
    return best


def shown(P: list[dict]) -> list[dict]:
    return [{"source": p["source"], "title": p["title"], "text": p["text"]} for p in P]


def everything(q: str, t: str, k: int = 5) -> list[dict]:
    """For the search box: passages from the user's reports and from the app's records."""
    a = [{"source": files.where(p), "title": p["title"] or "Report", "text": p["text"]} for p in files.search(q, 3, t)]
    return (a[:3] + shown(search(q, t, k)))[:k + 3]


def text(P: list[dict], name: str) -> str:
    """Basic mode: the passages themselves."""
    row = lambda p: "\n".join(f"- {x}" for x in p["text"].splitlines()) if "\n" in p["text"] else p["text"]
    return f"**{name}: what the app's records say**\n\n" + "\n\n".join(f"**{p['title']}**\n\n{row(p)}\n\n*Source: {p['source']}*" for p in P[:3])


# ---------- every company ----------

def _raw(t: str) -> str:
    p = company.profiles().loc[t]; return " ".join(x for x in (p.longBusinessSummary, p.industry, p.city) if isinstance(x, str))


@lru_cache(1)
def _all():
    """Word counts of what every company does. Counting takes several seconds, so they are saved."""
    P = company.profiles(); T = [t for t in P.index if t in data.companies().index and isinstance(P.longBusinessSummary[t], str)]; mark = [files.RULES, 2, len(T), int((data.DATA / "profiles.parquet").stat().st_mtime)]
    try:
        s = json.loads(STORE.read_text(encoding="utf-8")); s = s["words"] if s["mark"] == mark else None
    except (OSError, ValueError, KeyError, TypeError):
        s = None
    if s is None:
        s = {t: Counter(_norm(_raw(t))) for t in T}; new = STORE.with_suffix(f".{os.getpid()}.tmp")
        try: new.write_text(json.dumps({"mark": mark, "words": s}, ensure_ascii=False), encoding="utf-8"); os.replace(new, STORE)
        except OSError: pass
    df = Counter(w for d in s.values() for w in d); n = len(s)
    return s, {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}


REGIONS = {"south": "chennai bengaluru hyderabad secunderabad coimbatore kochi ernakulam thrissur visakhapatnam vijayawada mysore mangalore manipal belgaum tirupur madurai karur salem hosur guntur thiruvananthapuram",
           "north": "new_delhi delhi gurugram noida greater_noida faridabad ghaziabad chandigarh mohali panchkula ludhiana jalandhar kanpur lucknow agra hisar", "east": "kolkata bhubaneswar jamshedpur ranchi patna cuttack howrah",
           "west": "mumbai navi_mumbai thane pune nashik nagpur kolhapur aurangabad ahmedabad vadodara surat rajkot gandhinagar bhavnagar vapi"}


@lru_cache(1)
def _offices() -> dict:
    c = company.profiles().city; return {t: x.lower().replace(" ", "_") for t, x in c.items() if isinstance(x, str)}


def _places(q: str) -> tuple[str, set]:
    """The question without its places, and the head-office cities they stand for."""
    towns = {c for c in set(_offices().values()) if len(c) > 3}; got = set(); q = re.sub(r"\bbangalore\b", "Bengaluru", re.sub(r"\bgurgaon\b", "Gurugram", q, flags=re.I), flags=re.I)
    for r, c in REGIONS.items():
        if re.search(rf"\b{r}(?:ern)?(?: india)?\b", q, re.I): got |= set(c.split()); q = re.sub(rf"\b{r}(?:ern)?(?: india)?\b", " ", q, flags=re.I)
    for c in sorted(towns, key=len, reverse=True):
        if re.search(rx := rf"\b(?:in|from|near|at|based in) {re.escape(c.replace('_', ' '))}\b", q, re.I): got.add(c); q = re.sub(rx, " ", q, flags=re.I)
    return q, got


def market(q: str) -> bool:
    """Is this a question about which companies do something, rather than about one company or a ranking by figures?"""
    return bool(MARKET.search(q)) and not FIGURE.search(q) and not files.APP.search(q) and bool(terms(q))


def companies(q: str, k: int = 10) -> dict | None:
    """Companies whose description matches all the words asked about, best match first."""
    if not (data.DATA / "profiles.parquet").exists(): return None
    q, place = _places(q); w = terms(q)
    if not w: return None
    D, idf = _all(); out = []
    for t, d in D.items():
        if place and _offices().get(t) not in place: continue
        c = [_hit(x, d) for x in w]
        if all(c):
            size = sum(d.values()); out.append((sum((max(idf.get(y, 0) for y in ALIKE.get(x, (x,)))) * n * 2.2 / (n + 1.2 * (.4 + .6 * size / 120)) for x, n in zip(w, c)), t))
    if not out: return None
    F = company.table(); cap = lambda t: float(F.market_cap[t]) if t in F.index and pd.notna(F.market_cap[t]) else 0.0; rows = []
    for s, t in out:
        S = re.split(r"(?<=[a-z0-9)]\.) (?=[A-Z])|(?<=;) ", company.profiles().longBusinessSummary[t]); N = [Counter(_norm(x)) for x in S]; m = [sum(_hit(x, d) > 0 for x in w) for d in N]; i = int(np.argmax(m))
        rows.append((m[i] == len(w), s, t, S[i][:320] + ("..." if len(S[i]) > 320 else ""))) if len(out) <= 400 else rows.append((True, s, t, ""))
    near = [r for r in rows if r[0]] or rows      # the words belong together only if one sentence has them all
    near.sort(key=lambda r: -(r[1] + .6 * math.log10(1 + cap(r[2]))))
    return {"looked_for": w, "companies_found": len(near), "matches": [{"company": data.companies().Name[t], "symbol": t, "market_value_crore": round(cap(t)) or None, "description_says": x or company.about(t)[0][:200]} for _, _, t, x in near[:k]],
            **({"place": "Only companies with their head office there were searched."} if place else {}), "source": company.SOURCE, "note": "Found by matching words in company descriptions, so some may be missing and some may only use or supply the thing. Sorted by how well the description matches, not by quality. This is not a list of stocks to buy."}


def companies_text(r: dict) -> str:
    n = r["companies_found"]
    return (f"**{n:,} {'company matches' if n == 1 else 'companies match'}**" + (f"; the closest {len(r['matches'])} are below" if n > len(r["matches"]) else "") + "\n\n" +
            "\n".join(f"- **{x['company']}** ({x['symbol'][:-3]}): {x['description_says']}" for x in r["matches"]) + "\n\nThis matches words in company descriptions, so some may be missing or only loosely related. " + ("Only companies with their head office there were searched. " if "place" in r else "") + f"It is not a list of stocks to buy.\n\n*Source: {r['source']}.*")
