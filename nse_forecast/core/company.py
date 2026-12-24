"""Every company's accounts, valuation, people and business, and comparisons between companies.

Results count only if they were announced by 30 October 2026. Without an announcement date, the legal deadline for publishing is assumed."""
from __future__ import annotations
import json, re
from functools import lru_cache
import numpy as np
import pandas as pd
from core import data, files

FIN = "Financial Services"
SOURCE = "company accounts from Yahoo Finance"
NOTE = ("Accounts are consolidated figures from Yahoo Finance, using only results announced by 30 October 2026. ₹1 crore is ₹10 million. FY26 means April 2025 to March 2026. "
        "Copy amounts with the unit shown and do not convert them. Yahoo does not give bad loans, order books, guidance or the reasons behind a result: if asked, say the app does not have them, and that a report covering them can be added on the Company files page.")


# ---------- one company's figures ----------

@lru_cache(64)
def accounts(t: str) -> pd.DataFrame:
    """Rows: (freq, end). Columns: items, in the company's reporting currency."""
    p = data.DATA / "accounts.parquet"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_parquet(p, filters=[("Ticker", "==", t)])
    return d.pivot(index=["freq", "end"], columns="item", values="value").sort_index() if len(d) else pd.DataFrame()


@lru_cache(1)
def profiles() -> pd.DataFrame:
    p = data.DATA / "profiles.parquet"
    return pd.read_parquet(p).set_index("Ticker") if p.exists() else pd.DataFrame()


@lru_cache(1)
def table() -> pd.DataFrame:
    """One row per company with the measures used for ranking. Amounts in ₹ crore."""
    p = data.DATA / "fundamentals.parquet"
    return pd.read_parquet(p).set_index("Ticker") if p.exists() else pd.DataFrame()


def has(t: str | None) -> bool:
    return t is not None and t in profiles().index


def _part(t: str, f: str) -> pd.DataFrame:
    a = accounts(t); return a.loc[f] if len(a) and f in a.index.get_level_values(0) else pd.DataFrame()


def currency(t: str) -> str:
    c = profiles().financialCurrency.get(t) if has(t) else None
    return c if isinstance(c, str) else "INR"


def rate(cur: str, a, b) -> float:
    """Average rupees per unit of the reporting currency over a period."""
    if cur == "INR": return 1.0
    if cur != "USD": return np.nan
    return float(data.macro()["USD/INR"].dropna().loc[a:b].mean())


def money(v: float, cur: str = "INR") -> str:
    a = abs(v) / (1e7 if cur == "INR" else 1e6); s = f"{a:,.0f}" if a >= 100 else f"{a:,.1f}" if a >= 1 else f"{a:,.2f}"
    return ("-" if v < 0 else "") + (f"₹{s} crore" if cur == "INR" else f"US${s} million" if cur == "USD" else f"{cur} {s} million")


def top_line(d: pd.DataFrame) -> tuple[str, pd.Series]:
    """Banks report no single revenue figure, so their interest income is used and named as such."""
    for name, col in (("revenue", "Total Revenue"), ("revenue", "Operating Revenue"), ("interest income", "Interest Income")):
        if col in d and d[col].notna().sum() >= max(1, len(d) // 2): return name, d[col]
    return "revenue", pd.Series(np.nan, d.index)


def _col(d, c):
    return d[c] if c in d else pd.Series(np.nan, d.index)


def _change(new, old, cur, when="a year earlier") -> str:
    if not (np.isfinite(new) and np.isfinite(old)) or old == 0: return ""
    if old < 0 or new < 0: return f" (against {money(old, cur)} {when})"
    return f" ({'up' if new >= old else 'down'} {abs(100 * (new / old - 1)):.1f}% on {when})"


def quarter_name(e: pd.Timestamp) -> str:
    q = {6: 1, 9: 2, 12: 3, 3: 4}.get(e.month); fy = (e.year + (e.month > 3)) % 100
    return (f"Q{q} FY{fy:02d}, " if q else "") + f"the quarter to {e:%B %Y}"


def year_name(e: pd.Timestamp) -> str:
    return (f"FY{e.year % 100:02d}, " if e.month == 3 else "") + f"the year to {e:%B %Y}"


def _at(s: pd.Series, e: pd.Timestamp, months: int) -> float:
    k = e - pd.offsets.MonthEnd(months); return float(s.get(k, np.nan))


def quarterly(t: str, most: int = 5) -> list[str]:
    d, cur = _part(t, "Q"), currency(t); d = d[_col(d, "Net Income").notna()] if len(d) else d; out = []
    if not len(d): return out
    name, rev = top_line(d); np_ = _col(d, "Net Income")
    for e in d.index[::-1][:most]:
        r, p, eps, nii = rev[e], np_[e], _col(d, "Diluted EPS")[e], _col(d, "Net Interest Income")[e]
        x = [f"{name} {money(r, cur)}{_change(r, _at(rev, e, 12), cur)}"] if np.isfinite(r) else []
        if name == "interest income" and np.isfinite(nii): x.append(f"net interest income {money(nii, cur)}{_change(nii, _at(_col(d, 'Net Interest Income'), e, 12), cur)}")
        x.append(f"net {'loss' if p < 0 else 'profit'} {money(abs(p), cur)}{_change(p, _at(np_, e, 12), cur)}")
        if np.isfinite(r) and r > 0 and name == "revenue": x.append(f"net margin {100 * p / r:.1f}%")
        if np.isfinite(eps): x.append(f"earnings per share {'US$' if cur == 'USD' else '₹'}{eps:,.2f}")
        out.append(f"{quarter_name(e)}: " + "; ".join(x))
    return out


def yearly(t: str, most: int = 5) -> list[str]:
    d, cur = _part(t, "Y"), currency(t); d = d[_col(d, "Net Income").notna()] if len(d) else d; out = []
    if not len(d): return out
    name, rev = top_line(d); np_, eq = _col(d, "Net Income"), _col(d, "Stockholders Equity")
    for e in d.index[::-1][:most]:
        r, p = rev[e], np_[e]; before = _at(eq, e, 12); base = np.nanmean([eq[e], before]) if np.isfinite(eq[e]) else np.nan
        x = [f"{name} {money(r, cur)}{_change(r, _at(rev, e, 12), cur, 'the year before')}"] if np.isfinite(r) else []
        x.append(f"net {'loss' if p < 0 else 'profit'} {money(abs(p), cur)}{_change(p, _at(np_, e, 12), cur, 'the year before')}")
        if np.isfinite(r) and r > 0 and name == "revenue": x.append(f"net margin {100 * p / r:.1f}%")
        if np.isfinite(base) and base > 0: x.append(f"return on equity {100 * p / base:.1f}%")
        out.append(f"{year_name(e)}: " + "; ".join(x))
    return out


def balance(t: str) -> list[str]:
    a, cur = accounts(t), currency(t); out = []
    if not len(a): return out
    bank = is_bank(t)
    d = a.reset_index("freq", drop=True); d = d[~d.index.duplicated(keep="first")].sort_index()
    keep = [c for c in ("Total Assets", "Stockholders Equity", "Total Debt") if c in d]; b = d.dropna(subset=keep, how="any") if keep else d.iloc[:0]
    for e in list(b.index[::-1][:1]) + [k for k in b.index[::-1][1:] if k.month == b.index[-1].month][:2]:
        g = lambda c: float(_col(b, c)[e]); x = [f"total assets {money(g('Total Assets'), cur)}", f"shareholders' equity {money(g('Stockholders Equity'), cur)}", f"total debt {money(g('Total Debt'), cur)}"]
        if g("Stockholders Equity") > 0 and not bank: x.append(f"debt to equity {g('Total Debt') / g('Stockholders Equity'):.2f}")
        cash = g("Cash Cash Equivalents And Short Term Investments"); cash = cash if np.isfinite(cash) else g("Cash And Cash Equivalents")
        if np.isfinite(cash): x.append(f"cash and short-term investments {money(cash, cur)}")
        if g("Current Liabilities") > 0 and np.isfinite(g("Current Assets")): x.append(f"current ratio {g('Current Assets') / g('Current Liabilities'):.2f}")
        out.append(f"At the end of {e:%B %Y}: " + "; ".join(x))
    return out


def cash_flow(t: str) -> list[str]:
    d, cur = _part(t, "Y"), currency(t); out = []
    for e in (d.index[::-1][:4] if len(d) else []):
        x = [f"{w} {money(k * v, cur)}" for w, c, k in (("cash from operations", "Operating Cash Flow", 1), ("spending on equipment and buildings", "Capital Expenditure", -1), ("free cash flow", "Free Cash Flow", 1), ("dividends paid", "Cash Dividends Paid", -1)) if np.isfinite(v := float(_col(d, c)[e]))]
        if x: out.append(f"{year_name(e)}: " + "; ".join(x))
    return out


def is_bank(t: str) -> bool:
    return has(t) and profiles().sector.get(t) == FIN


def valuation(t: str) -> list[str]:
    f = table()
    if t not in f.index: return []
    x = f.loc[t]; out = []; g = lambda c: float(x[c]) if pd.notna(x[c]) else np.nan
    if np.isfinite(g("market_cap")): out.append(f"Market value at the 30 October 2026 close: ₹{g('market_cap'):,.0f} crore")
    if np.isfinite(g("pe")): out.append(f"Price to earnings: {g('pe'):.1f} times, using net profit for the four quarters to {x.ttm_end:%B %Y}" + _peer(t, "pe", " times"))
    elif np.isfinite(g("profit_ttm")) and g("profit_ttm") <= 0: out.append(f"Price to earnings: not meaningful, because it made a loss over the four quarters to {x.ttm_end:%B %Y}")
    if np.isfinite(g("pb")): out.append(f"Price to book value: {g('pb'):.2f} times" + _peer(t, "pb", " times"))
    if np.isfinite(g("roe")): out.append(f"Return on equity, latest year: {g('roe'):.1f}%" + _peer(t, "roe", "%"))
    if np.isfinite(g("dividend_yield")): out.append(f"Dividends paid over the past year: {g('dividend_yield'):.2f}% of the 30 October 2026 price")
    return out


def _peer(t: str, c: str, unit: str) -> str:
    f = table(); k = f.kind.get(t); s = f[(f.kind == k) & (f.turnover >= 1)][c].dropna() if isinstance(k, str) else []
    return f" (middle of {len(s)} companies in {k}: {s.median():.1f}{unit})" if len(s) >= 8 else ""


def about(t: str, long: bool = False) -> list[str]:
    p = profiles().loc[t]; s = p.longBusinessSummary if isinstance(p.longBusinessSummary, str) else ""; out = []
    if s: out.append(s if long else " ".join(re.split(r"(?<=[a-z0-9)]\.) (?=[A-Z])", s)[:2])[:450])
    what = [x for x in (p.sector, p.industry) if isinstance(x, str)]; where = [x for x in (p.city, p.state) if isinstance(x, str)]
    if what: out.append("Industry: " + ", ".join(what))
    if where: out.append("Head office: " + ", ".join(where))
    if pd.notna(p.fullTimeEmployees): out.append(f"Full-time employees: {int(p.fullTimeEmployees):,}")
    if isinstance(p.website, str): out.append("Website: " + p.website)
    return out


def people(t: str) -> list[str]:
    p = profiles().loc[t]; o = json.loads(p.officers); when = f"as listed by Yahoo Finance on {pd.Timestamp(p.got):%d %B %Y}, which may be out of date"
    return [f"Senior people, {when}: " + "; ".join(f"{re.sub(r' +', ' ', n)} ({r})" for n, r in o if n and r)] if o else []


def owners(t: str) -> list[str]:
    p = profiles().loc[t]; a, b = p.heldPercentInsiders, p.heldPercentInstitutions
    x = [f"insiders, mostly the promoters, {100 * a:.1f}%"] * bool(pd.notna(a)) + [f"institutions {100 * b:.1f}%"] * bool(pd.notna(b))
    return [f"Share of the company held, as listed by Yahoo Finance on {pd.Timestamp(p.got):%d %B %Y}: " + "; ".join(x)] if x else []


def frame(t: str, freq: str) -> pd.DataFrame:
    """Results as a table for the page, newest first, in ₹ crore or US$ million."""
    d, cur = _part(t, freq), currency(t); d = d[_col(d, "Net Income").notna()] if len(d) else d
    if not len(d): return pd.DataFrame()
    name, r = top_line(d); k = 1e7 if cur == "INR" else 1e6; p = _col(d, "Net Income")
    x = pd.DataFrame({"Period": [(quarter_name if freq == "Q" else year_name)(e).split(", ")[0].replace("the quarter to ", "").replace("the year to ", "") for e in d.index], "Ended": d.index, name.capitalize(): r / k, "Net profit": p / k, "Net margin": 100 * p / r.where(r > 0) if name == "revenue" else np.nan, "EPS": _col(d, "Diluted EPS")})
    if freq == "Y": x["Free cash flow"], x["Total debt"] = _col(d, "Free Cash Flow") / k, _col(d, "Total Debt") / k
    return x.dropna(axis=1, how="all")[::-1].reset_index(drop=True)


# ---------- questions ----------

PARTS = {      # part: (heading, function, words that ask for it)
    "quarters": ("Quarterly results", quarterly, r"quarter|\bq[1-4]\b|results?\b|latest|recent|revenue|sales|profits?|earnings|\beps\b|margin|income|\bloss|growth|growing|doing|perform|financial|fundamental|turnover"),
    "years": ("Yearly results", yearly, r"year|annual|\bfy ?'?\d\d|\b20\d\d\b|revenue|sales|profits?|margin|growth|growing|return on|\broe\b|income|\bloss|financial|fundamental|strength|weakness|turnover|strong|healthy"),
    "balance": ("Balance sheet", balance, r"debt|borrow|\bloans?\b|leverage|balance sheet|assets|liabilit|equity|\bcash\b(?! flow)|liquid|current ratio|net worth|financial|fundamental|strength|weakness|\brisks?\b|solven|bankrupt|strong|healthy"),
    "cash": ("Cash flow", cash_flow, r"cash flow|\bfcf\b|capex|capital expenditure|spending|dividend|invest(ing|ed|ment)s? in|fundamental|strength|weakness"),
    "value": ("Valuation", valuation, r"market (cap|value)|valu|\bp/?e\b|p/b|price[- ]to|earnings multiple|expensive|cheap|book value|return on|\broe\b|dividend yield|dividend|\bworth\b|fundamental|how (big|large)"),
    "about": ("Business", lambda t: about(t, True), r"what does|what do they|what is .* business|business|products?|services|segments?|sector|industry|head ?quarter|head office|located|based|website|employees?|staff|workforce|founded|about|overview|\bdoes .* (do|make|sell)"),
    "people": ("People", people, r"\bceo\b|\bcfo\b|\bmd\b|managing director|chair(man|person)|management|who (runs|leads|heads|is running)|leader|director|executive|officers?|boss|\bhead of\b"),
    "owners": ("Ownership", owners, r"who owns|owners?\b|ownership|promoter|shareholding|shareholders?\b|insider|institution|\bfiis?\b|\bdiis?\b|stake"),
}
ASKS = re.compile(r"(which|what) (sector|industry)|(strong|weak|good|solid) company|revenue|\bsales\b|\bturnover\b|(net|quarterly|annual|yearly|operating) (profit|loss)|profit (margin|growth|after|before|in|for|of|last|this|fall|rise|grow|fell|rose)|\bprofits?\b(?!.*\b(shares|sell|buy|bought|if)\b)|profitab|loss[- ]making|(making|made|make) (a )?(loss|money)|\bearnings\b|\beps\b|\bmargins?\b|\bp/?e\b(?! \d)|p/b|"
                  r"price[- ]to[- ](earnings|book)|market (cap|value|capitali[sz]ation)|valuation|(under|over)-?valued|\b(expensive|cheap)\b|\bdebts?\b|borrowings?|leverage|cash flow|\bcash\b (does|reserve|balance|pile|position)|how much cash|balance sheet|\bassets\b|liabilit|return on|\broe\b|net worth|book value|current ratio|"
                  r"fundamentals?|financials\b|financially|\b(healthy|solvent|bankrupt)\b|financial (health|position|result|performance|strength|condition)|quarterly|\bq[1-4]\b|\bfy ?'?\d\d|\bresults\b|\bcapex\b|dividends? paid|dividend yield|employees|workforce|headcount|\bceo\b|\bcfo\b|managing director|chair(man|person)|who (runs|leads|owns|heads|is running|is the (head|boss))|"
                  r"management|promoters?|shareholding|ownership|\bstake\b|what (does|do) .*\b(do|make|sell)\b|\bbusiness(es)?\b|products?\b|what services|head ?quarter|head office|website|order ?book|guidance|bad loans?|\bg?npas?\b|\bnims?\b|competitors?|\bpeers?\b|strengths\b|weakness(es)?|annual report|filing|documents?\b|\bfiles?\b", re.I)


def asks(q: str) -> bool:
    """Is this about a company's business, results, people or owners, rather than its share price or the models?"""
    if re.search(r"\d+ *(shares|stocks|units|qty)|\b(buy|bought|sell) \d|trend report|score ?-?(sheet|card)|daily (record|price)|\bevents?\b", q, re.I) or files.APP.search(q):
        return False
    return bool(ASKS.search(q))


def parts(q: str) -> list[str]:
    s = [k for k, (_, _, rx) in PARTS.items() if re.search(rx, q, re.I)]
    return s or ["about", "quarters", "years", "value"]


def lookup(t: str, question: str, k: int = 4, comparing: bool = False) -> dict:
    """What the assistant's tool returns: the parts of the accounts the question is about, and passages from any reports the user added."""
    t = t if t.endswith(".NS") else t + ".NS"
    if r := files.direct(question, t):
        return r | {"passages": files.shown(r["passages"])}
    if t == files.TICKER and files.has(t):
        return files.lookup(question) | ({"consolidated_yearly_results_for_comparing_with_other_companies": yearly(t, 3), "their_source": SOURCE} if comparing and has(t) else {})
    p = files.search(question, k, t); name = data.companies().Name[t]
    if not has(t):
        return {"company": name, "note": "The app has no accounts for this company."} if not p else {"company": name, "passages_from_reports_the_user_added": files.shown(p)}
    want = parts(question); got = {PARTS[x][0]: r for x in want if (r := PARTS[x][1](t))}
    if currency(t) != "INR" and t in table().index and {"quarters", "years", "balance"} & set(want) and pd.notna(table().profit[t]):
        f = table().loc[t]; got["In rupees, for comparing with other companies"] = [f"Year to {f.year_end:%B %Y}, at the average exchange rate of that year: revenue about ₹{f.revenue:,.0f} crore; net profit about ₹{f.profit:,.0f} crore" + (f"; latest total debt about ₹{f.debt:,.0f} crore" if pd.notna(f.debt) else "")]
    empty = [PARTS[x][0].lower() for x in want if PARTS[x][0] not in got]
    if "about" not in want and (r := about(t)): got["Business"] = r[:2]
    q = _part(t, "Q"); q = q.index[_col(q, "Net Income").notna()] if len(q) else []
    if PARTS["quarters"][0] in got and len(q) > 1 and (np.diff(q[-5:]) > np.timedelta64(100, "D")).any(): got[PARTS["quarters"][0]].append("At least one quarter in between is missing from the data")
    if PARTS["quarters"][0] in got and len(q) and q[-1] < pd.Timestamp("2026-06-30"): got[PARTS["quarters"][0]].append(f"The newest quarter held is the one to {q[-1]:%B %Y}: later ones are missing from the data, so say this is not the latest")
    odd = {"caution": "Some of Yahoo's figures for this company contradict each other, so treat its figures with care. Say so."} if t in table().index and bool(table().odd[t]) else {}
    from core import rag
    more = rag.shown(rag.search(question, t, 3)) if not any(re.search(rx, question, re.I) for _, _, rx in PARTS.values()) else []      # none of the headings was asked for by name
    return {"company": name, "symbol": t, **({"best_matching_records": more} if more else {}), **got, **({"not_available": empty} if empty else {}), **({"passages_from_reports_the_user_added": files.shown(p)} if p else {}), **odd, "note": NOTE}


def answer(t: str, q: str) -> str | None:
    """Basic mode: the same facts as a list."""
    r = lookup(t, q); name = r["company"]; heads = {v[0] for v in PARTS.values()}; want = {PARTS[x][0] for x in parts(q)}
    body = "\n\n".join(f"**{h}**\n\n" + "\n".join(f"- {x[:1].upper() + x[1:]}" for x in v) for h, v in r.items() if h in heads & want)
    docs = "\n\n".join(f"{p['text']}\n\n*Source: {p['source']}*" for p in r.get("passages_from_reports_the_user_added", [])[:2])
    if not body and not docs: return None
    return f"**{name}**\n\n" + (f"From the reports you added:\n\n{docs}\n\n" if docs else "") + body + (f"\n\n*Source: {SOURCE}, using results announced by 30 October 2026.*" if body else "") + ("\n\nSome of Yahoo's figures for this company contradict each other, so treat these figures with care." if "caution" in r else "")


# ---------- comparing companies ----------

METRICS = {      # name: (label, unit, words that ask for it, larger is what "best" means)
    "market_cap": ("market value", "₹ crore", r"market (cap|value|capitali[sz]ation)|biggest|largest|most valuable", True),
    "profit_growth": ("net profit growth, latest year", "%", r"(profit|earnings) growth|growth in (profit|earnings)|(profits?|earnings) (grew|grow\w*|rose|increased)|fastest[- ]growing profit|grew (profits?|earnings)", True),
    "revenue_growth": ("revenue growth, latest year", "%", r"(revenue|sales) growth|growth in (revenue|sales)|(revenue|sales) (grew|grow\w*|rose)|fastest[- ]growing|grew", True),
    "margin": ("net margin, latest year", "%", r"margins?", True),
    "profit": ("net profit, latest year", "₹ crore", r"profit|earnings|made the most money|earn(s|ed)? the most|\bloss(es)?\b", True),
    "revenue": ("revenue, latest year", "₹ crore", r"revenue|sales|turnover", True),
    "pe": ("price to earnings", "times", r"\bp/?e\b|price[- ]to[- ]earnings|cheapest|most expensive|valuation|undervalued|overvalued", False),
    "pb": ("price to book value", "times", r"\bp/b\b|price[- ]to[- ]book|book value", False),
    "roe": ("return on equity, latest year", "%", r"return on equity|\broe\b", True),
    "debt_to_equity": ("debt to equity", "times", r"debt[- /]to[- /]equity|leverage|leveraged|debt[- ]free|indebted", False),
    "debt": ("total debt", "₹ crore", r"\bdebts?\b|borrow", False),
    "free_cash_flow": ("free cash flow, latest year", "₹ crore", r"cash flow|\bfcf\b", True),
    "dividend_yield": ("dividends over the past year as a share of price", "%", r"dividend", True),
    "employees": ("full-time employees", "", r"employees|workforce|staff|employer", True),
}
SECTORS = {r"\bbanks?\b|banking": "Banks", r"\bit\b(?= (compan|stock|sector|firm|service|industr))|\bIT\b|software|tech(nology)?\b": "Information Technology|Software", r"pharma\w*|drug": "Drug|Pharma", r"health ?care|hospitals?": "Healthcare|Medical|Drug", r"\bautos?\b|automobile|car ?makers?|vehicle": "Auto",
           r"\bfmcg\b|consumer goods": "Fast Moving Consumer Goods|Consumer Defensive", r"\bsteel\b": "Steel", r"\bmetals?\b|mining": "Metals|Steel|Aluminum|Mining|Copper", r"cement|construction materials": "Building Materials|Construction Materials", r"\boil\b|\bgas\b|petroleum": "Oil", r"\bpower\b|utilit|electricity": "Power|Utilities", r"telecom": "Telecom",
           r"insur\w+": "Insurance", r"real ?estate|realty|property": "Real Estate|Realty", r"chemicals?": "Chemical", r"textiles?|apparel|clothing": "Textile|Apparel", r"financ(e|ial)( services)? (compan|stock|firm|sector)|\bnbfcs?\b": "Financial Services|Credit Services", r"defen[cs]e|aerospace": "Aerospace", r"airlines?": "Airlines", r"hotels?": "Lodging", r"sugar|tea\b|food": "Food|Confectioners|Beverages", r"retail\b": "Retail", r"media|entertainment": "Media|Entertainment|Broadcasting"}
RANKS = re.compile(r"\b(which|what|top|list|show|name|rank)\b.*\b(compan(y|ies)|stocks?|shares?|firms?|banks?|business(es)?|insurers?|airlines?|hotels?|employer)\b|\b(top|best|biggest|largest|highest|lowest|cheapest|most|least)\b.*\b(compan(y|ies)|stocks|firms|banks|insurers)\b|\b(companies|stocks|firms|banks|insurers)\b.*\b(most|least|highest|lowest|biggest|largest)\b|\b(fastest|slowest)[- ]growing\b.*\b(companies|stocks|firms|banks)\b|\bdebt[- ]free\b.*\b(companies|stocks|firms)\b", re.I)


def rank(metric: str, industry: str = "", count: int = 10, lowest: bool = False, size: float = 0) -> dict:
    """Companies in order of one measure."""
    if metric not in METRICS: raise ValueError(f"metric must be one of {list(METRICS)}")
    f = table(); label, unit, _, _ = METRICS[metric]
    if not len(f): raise ValueError("Company accounts have not been downloaded to this copy of the app.")
    d = f[f[metric].notna() & (f.turnover >= 1) & ~f.odd]
    if metric in ("pe", "pb", "roe", "margin", "profit_growth", "revenue_growth", "debt_to_equity", "dividend_yield"): d = d[d.market_cap >= (size or 1000)]      # tiny companies give extreme ratios
    if metric == "margin": d = d[d.revenue >= 100]
    if metric in ("debt_to_equity", "debt", "free_cash_flow", "margin") and not re.search("bank|financ|insur", industry, re.I): d = d[d.sector != FIN]      # borrowing is a lender's raw material, so it is not comparable
    if industry:
        rx = next((v for k, v in SECTORS.items() if re.search(k, industry, re.I)), re.escape(industry)); d = d[d.kinds.str.contains(rx, case=False, regex=True)]
        if not len(d): raise ValueError(f"No companies match the industry '{industry}'. Industries include: {', '.join(sorted(f.kind.dropna().unique())[:60])}")
    d = d.sort_values(metric, ascending=lowest); n = max(1, min(int(count), 25)); show = lambda v: f"{v:,.0f}" if unit in ("₹ crore", "") else f"{v:,.1f}" if unit == "%" else f"{v:,.2f}"
    return {"measure": label, "unit": unit, "order": "lowest first" if lowest else "highest first", "companies_compared": len(d), "industry": industry or "all",
            "ranking": [{"rank": i, "company": x.Name, "symbol": t, "value": (f"{'-' if x[metric] < 0 else ''}₹{show(abs(x[metric]))} crore" if unit == "₹ crore" else show(x[metric]) + ("%" if unit == "%" else f" {unit}" if unit else "")), "industry": x.kind} for i, (t, x) in enumerate(d.head(n).iterrows(), 1)],
            "note": "From accounts on Yahoo Finance announced by 30 October 2026, with prices of that day. Only companies trading at least ₹1 crore a day" + (" and worth at least ₹1,000 crore" if metric in ("pe", "pb", "roe", "margin", "profit_growth", "revenue_growth", "debt_to_equity", "dividend_yield") else "") + " are compared. Companies that lack this figure, or whose figures disagree, are left out. One-off gains or losses, such as selling a business, can distort profit, margins and price to earnings. A high or low figure is not a reason to buy."}


@lru_cache(1)
def _bank_names() -> re.Pattern:
    """Names such as "HDFC Bank" and "Bank of Baroda", whose last word must not be read as "banks"."""
    n = {re.sub(r"^the | (limited|ltd\.?)$", "", x.strip(), flags=re.I) for x in data.companies().Name if re.search(r"\bbank\b", x, re.I)} | {"SBI Bank", "Kotak Bank", "IDFC Bank", "RBL Bank", "J&K Bank", "Indian Bank"}
    return re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(n, key=len, reverse=True))) + r")\b(?:'s)?", re.I)


def rank_question(q: str) -> dict | None:
    """The ranking a question such as "which bank has the highest profit" asks for, or None."""
    if not RANKS.search(_bank_names().sub(" ", q)) or files.APP.search(q) or re.search(r"volatil|risk|calm|stable|safe|chance|forecast|predict|will (rise|fall)|likely|\bnext\b|\bfell\b|\bfall\b|price (rise|fall|change)|crash|\bapp\b|did best|\bwill\b|should|invest|\breturns?\b(?! on)|best day|to buy", q, re.I): return None
    m = next((k for k, v in METRICS.items() if re.search(v[2], q, re.I)), None)
    if m is None or (m == "market_cap" and re.search(METRICS["profit"][2] + "|" + METRICS["revenue"][2] + "|debt|dividend|employ", q, re.I)):
        m = next((k for k, v in METRICS.items() if k != "market_cap" and re.search(v[2], q, re.I)), None)
    if m is None: return None
    low = bool(re.search(r"lowest|smallest|least|cheapest|worst|slowest|undervalued|debt[- ]free|\bloss(es)?\b|biggest loss|\blow\b", q, re.I)) and not re.search(r"highest|most expensive", q, re.I)
    ind = next((x[0] for k in SECTORS if (x := re.search(k, q, re.I if k.startswith(r"\bbanks") or "IT" not in k else 0))), ""); n = re.search(r"\b(?:top|best|biggest|largest|show|list|the)\s+(\d{1,2})\b|\b(\d{1,2}) (?:compan|stocks|banks|firms)", q, re.I)
    try:
        return rank(m, ind, int(n[1] or n[2]) if n else 5, low)
    except ValueError:
        return None


def side_by_side(ts: list[str]) -> list[str]:
    """Each measure for the companies named in a question, already put in order, in rupees."""
    f = table(); f = f.loc[[t for t in ts if t in f.index]]; out = []
    for m in ("revenue", "revenue_growth", "profit", "profit_growth", "margin", "roe", "market_cap", "pe", "pb", "debt", "debt_to_equity", "dividend_yield"):
        d = f[m].dropna().sort_values(ascending=False); label, unit, _, _ = METRICS[m]
        if len(d) < 2 or (m in ("debt", "debt_to_equity") and (f.sector == FIN).any()): continue
        show = lambda v: f"{'-' if v < 0 else ''}₹{abs(v):,.0f} crore" if unit == "₹ crore" else f"{v:,.1f}%" if unit == "%" else f"{v:,.2f} times"
        out.append(f"{label}: " + ", then ".join(f"{f.Name[t]} {show(v)}" for t, v in d.items()) + " (highest first)")
    return out


def rank_text(r: dict) -> str:
    return (f"**{r['measure'][:1].upper() + r['measure'][1:]}, {r['order']}**" + (f", {r['industry']}" if r["industry"] != "all" else "") + f" ({r['companies_compared']:,} companies compared)\n\n| | Company | {r['measure'][:1].upper() + r['measure'][1:]} |\n|---|---|---|\n" +
            "\n".join(f"| {x['rank']} | {x['company']} | {x['value']} |" for x in r["ranking"]) + f"\n\n{r['note']}")


# ---------- built once, after a download ----------

def fix_currency() -> list[str]:
    """Yahoo labels some companies' rupee accounts as dollars. Sales worth over 12 times the company's market value give that away."""
    A = pd.read_parquet(data.DATA / "accounts.parquet"); P = pd.read_parquet(data.DATA / "profiles.parquet").set_index("Ticker"); c = data.companies(); wrong = []
    y = A[(A.freq == "Y")].sort_values("end").groupby(["Ticker", "item"]).value.last().unstack()
    for t in P.index[P.financialCurrency.fillna("INR").ne("INR")]:
        if t in y.index:
            x = y.loc[t]; r = x.get("Total Revenue", np.nan); r = r if pd.notna(r) else x.get("Interest Income", np.nan); cap = x.get("Ordinary Shares Number", np.nan) * c.Close.get(t, np.nan)
            if r * 85 > 12 * cap and r < 12 * cap: wrong.append(t)
    P.loc[wrong, "financialCurrency"] = "INR"; P.reset_index().to_parquet(data.DATA / "profiles.parquet", index=False); profiles.cache_clear()
    return wrong


def build_table() -> pd.DataFrame:
    A = pd.read_parquet(data.DATA / "accounts.parquet"); W = A.pivot(index=["Ticker", "freq", "end"], columns="item", values="value").sort_index(); c = data.companies(); P = profiles(); rows = []
    H = pd.read_parquet(data.DATA / "prices.parquet", columns=["Ticker", "Date", "Dividends", "Stock Splits"]); H = H[(H.Date > data.CUTOFF - pd.DateOffset(years=2)) & (H.Date <= data.CUTOFF)]
    S = {t: g for t, g in H[H["Stock Splits"].fillna(0) > 0].groupby("Ticker")}; D = H[(H.Date > data.CUTOFF - pd.DateOffset(years=1))].groupby("Ticker").Dividends.sum()
    have = set(W.index.get_level_values(0)); shares = {k["t"]: k["check"].get("sharesOutstanding") for k in map(json.loads, (data.DATA / "raw" / "company.jsonl").open(encoding="utf-8"))}
    for t in P.index:
        x = {"Ticker": t, "Name": c.Name.get(t), "turnover": c.Turnover_cr.get(t), "sector": P.sector[t], "employees": P.fullTimeEmployees[t]}; nse, y1, y2 = c.Industry.get(t), P.sector[t], P.industry[t]
        x["kind"] = y2 if isinstance(y2, str) else nse if isinstance(nse, str) else None; x["kinds"] = " | ".join(k for k in (nse, y1, y2) if isinstance(k, str)); x["odd"] = False; price = c.Close.get(t)
        if t in have:
            w, cur = W.loc[t], currency(t); q = w.loc["Q"].dropna(axis=1, how="all") if "Q" in w.index.get_level_values(0) else pd.DataFrame(); y = w.loc["Y"].dropna(axis=1, how="all") if "Y" in w.index.get_level_values(0) else pd.DataFrame()
            fx = lambda e, m: rate(cur, e - pd.DateOffset(months=m), e) / 1e7; spot = lambda e: rate(cur, e - pd.Timedelta(days=7), e) / 1e7
            if "Net Income" in y and y["Net Income"].notna().any():
                y1_ = y[y["Net Income"].notna()]; e = y1_.index[-1]; p, p0 = y1_["Net Income"][e], _at(y1_["Net Income"], e, 12); _, r = top_line(y1_); r, r0 = r.get(e, np.nan), _at(r, e, 12); eq = _col(y1_, "Stockholders Equity"); base = np.nanmean([eq[e], _at(eq, e, 12)]) if np.isfinite(eq[e]) else np.nan
                x |= {"year_end": e, "profit": p * fx(e, 12), "revenue": r * fx(e, 12), "margin": 100 * p / r if r > 0 else np.nan, "profit_growth": 100 * (p / p0 - 1) if p > 0 and p0 * fx(e, 12) >= 10 else np.nan, "revenue_growth": 100 * (r / r0 - 1) if r0 * fx(e, 12) >= 50 else np.nan, "roe": 100 * p / base if base > 0 else np.nan, "free_cash_flow": _col(y1_, "Free Cash Flow")[e] * fx(e, 12)}
                if e < data.CUTOFF - pd.DateOffset(months=20): x |= {k: np.nan for k in ("profit", "revenue", "margin", "profit_growth", "revenue_growth", "roe", "free_cash_flow")}      # too old to rank
            if "Net Income" in q:
                n = q["Net Income"].dropna()
                if len(n) >= 4 and (n.index[-1] - n.index[-4]).days < 290 and n.index[-1] > data.CUTOFF - pd.DateOffset(months=8): x |= {"profit_ttm": n.iloc[-4:].sum() * fx(n.index[-1], 12), "ttm_end": n.index[-1]}
                if "profit_ttm" not in x and pd.notna(x.get("profit", np.nan)): x |= {"profit_ttm": x["profit"], "ttm_end": x["year_end"]}      # some quarters are missing, so use the latest full year
                for e in (y.index if "Net Income" in y else []):      # a year must equal the sum of its quarters
                    k = n[(n.index > e - pd.DateOffset(months=11)) & (n.index <= e)]
                    if len(k) == 4 and abs(k.sum() - y["Net Income"][e]) > .25 * max(abs(y["Net Income"][e]), 1e7): x["odd"] = True
            b = w.reset_index("freq", drop=True); b = b[~b.index.duplicated()].sort_index(); last = lambda col: (s.index[-1], s.iloc[-1]) if col in b and len(s := b[col].dropna()) else (None, np.nan)
            e, sh = last("Ordinary Shares Number")
            if e is not None and pd.notna(price):
                k = float(S[t].loc[S[t].Date > e, "Stock Splits"].prod()) if t in S else 1.0; now = shares.get(t) or sh * k; near = lambda u, v: v > 0 and .85 < u / v < 1.15
                # The accounts sometimes already include a later split, today's count is sometimes out of date, and a split after October shows only in today's count
                sh = sh if near(now, sh) or (k > 1 and near(now * k, sh)) else sh * k if near(now, sh * k) else now
                x["market_cap"] = sh * price / 1e7
            if x.get("revenue", 0) > 40 * x.get("market_cap", np.inf): x["odd"] = True      # a units mistake
            e, d = last("Total Debt"); f, k = last("Stockholders Equity")
            if e is not None: x["debt"] = d * spot(e)
            if f is not None and k > 0:
                x["pb"] = x.get("market_cap", np.nan) / (k * spot(f)); x["debt_to_equity"] = d / k if e is not None else np.nan
            if x.get("profit_ttm", 0) > 0: x["pe"] = x.get("market_cap", np.nan) / x["profit_ttm"]
        if pd.notna(price) and price > 0 and D.get(t, 0) > 0: x["dividend_yield"] = 100 * D[t] / price
        rows.append(x)
    F = pd.DataFrame(rows); F["odd"] = F.odd.astype(bool); F["kinds"] = F.kinds.fillna("")
    F.to_parquet(data.DATA / "fundamentals.parquet", index=False); return F
