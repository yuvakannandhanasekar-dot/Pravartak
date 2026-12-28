"""Documents the user supplied about a company: adding them, search over their text, and for HDFC Bank their dated events and results, and what analysts' targets imply.

Reports can be added for any company. HDFC Bank's six came first and were checked by hand. Nothing dated after 30 October 2026 is kept, and for that company the app uses nothing later than that day."""
from __future__ import annotations
import hashlib, json, math, os, re, shutil, subprocess, tempfile, uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from core import data

TICKER = "HDFCBANK.NS"
MAX_PAGES = 2000      # in one report
MAX_MB = 400
GROUP = ("HDFCLIFE.NS", "HDBFS.NS", "HDFCAMC.NS")      # its listed subsidiaries, whose results the bank's filing also gives
DIR = data.DATA / "files" / "HDFCBANK"
STOP = "HDFC Bank's data in this app stops at 30 October 2026, so there is no later price, news or result for it."

# the same idea is worded differently in each report, so both the text and the question are put into these words first
SAME = [(r"net interest margins?|\bnims?\b|\bmargins?\b", " nim "), (r"net interest income|\bnii\b", " nii "), (r"gross (?:npas?|non[- ]?performing (?:assets?|loans?))|\bgnpas?\b", " gnpa npa "), (r"net (?:npas?|non[- ]?performing (?:assets?|loans?))|\bnnpas?\b", " nnpa npa "),
        (r"bad loans?|non[- ]?performing (?:assets?|loans?)|asset quality|\bnpas?\b", " npa gnpa "), (r"net profits?|profits? after tax|\bpat\b|\bearned a profit", " pat "), (r"profits? before tax|\bpbt\b", " pbt "), (r"earnings per share|\beps\b", " eps "),
        (r"return on (?:average )?equity|\broae?\b(?<!a)|\broe\b", " roe "), (r"return on (?:average )?assets?|\broa\b", " roa "), (r"capital adequacy(?: ratio)?|\bcrar\b|\bcar\b(?! loan)|capital ratios?", " capitaladequacy "), (r"\bcet[- ]?1\b", " cet1 capitaladequacy "), (r"tier (?:1|i)\b", " tier1 capitaladequacy "),
        (r"cost[- ]to[- ]income|cost[- /]+income", " costincome "), (r"credit[- ]deposit|loans?[- /]to[- ]deposits?|\bcd ratio|loans?/deposits?|\bldr\b", " creditdeposit "), (r"liquidity coverage(?: ratio)?|\blcr\b", " lcr "), (r"\badvances?\b|\bloans?\b|\blending\b|loan ?book|credit growth", " loan "),
        (r"\bcasa\b|current (?:and|&) savings?(?: accounts?)?|low[- ]cost deposits?", " casa deposit "), (r"book value|\bbv(?:/sh)?\b|\babv\b", " bookvalue "), (r"target prices?|price targets?|\btp\b|\btargets?\b", " target "), (r"\bratings?\b|\brecommendations?\b|\breco\b", " rating "), (r"chief executive(?: officer)?|\bmd ?(?:&|and)? ?ceo\b|\bmanaging director\b|\bceo\b|\bheads? of\b|\bboss\b|\bmd\b|\b(?:is|who) (?:running|runs|leads|leading|in charge)\b|\brunning (?:the|hdfc)\b", " ceo "),
        (r"chief financial officer|finance chief|\bcfo\b", " cfo "), (r"chairman|chairperson|\bchair\b", " chairman "), (r"\bstaff\b|employees?|headcount|workforce", " employee "), (r"mortgages?|home loans?|housing loans?", " homeloan loan "), (r"auto loans?|car loans?|vehicle loans?", " auto loan "), (r"slippages?", " slippage "), (r"provisions?|provisioning|credit costs?", " provision "), (r"subsidiar(?:y|ies)|group compan(?:y|ies)", " subsidiary "),
        (r"foreign (?:institution\w*|investors?|portfolio)|\bfiis?\b|\bfpis?\b", " foreign institution shareholding "), (r"who owns|shareholders?|shareholding|\bowners?(?:hip)?\b|promoters?", " shareholding "), (r"dividends?|\bdps\b", " dividend "), (r"lawsuits?|\bsued\b|legal case|class[- ]action|litigation", " lawsuit "), (r"dubai|\bdfsa\b|\bdifc\b|\bat-?1\b", " dubai "), (r"estimates?|forecasts?|expected|projections?|guidance", " estimate "),
        (r"\btrack record\b|\breliab\w+|\baccura\w+|how (?:right|wrong)\b|came true", " reliable "), (r"\brisks?\b|\bconcerns?\b|\bthreats?\b|\bweakness\w*", " risk "), (r"\bstrengths?\b|\bpositives?\b", " strength "), (r"price[- ]to[- ]earnings?|\bp/?e\b(?: ratio)?", " pe valuation "), (r"\bp/a?bv?\b|price[- ]to[- ]book", " pb valuation bookvalue "), (r"motilal(?: oswal)?|\bmosl\b", " motilal "), (r"idbi(?: capital)?", " idbi "), (r"anand rathi", " anandrathi "), (r"icici direct|icici securities", " icicidirect "), (r"\bagm\b", " meeting ")]
SAME = [(re.compile(a, re.I), b) for a, b in SAME]
COMMON = frozenset("the a an and or of for in on at to is are was were be been by with from as it its this that these those what which who whom how much many did do does has have had will would can could should about tell me my give show say says said please hdfc bank banks hdfcb limited ltd "
                   "stock share company i you we they he she their there than then also any all more most not no if so work doing perform performed performing happen happened happening going forward last now current currently latest recent into over under up down per rs inr bn crore billion".split())
DATE = re.compile(r"(?:19|20)\d\d|january|february|march|april|may|june|july|august|september|october|november|december")      # on nearly every page, so they say little
WHO = {"motilal": "mosl", "idbi": "idbi", "anandrathi": "anand", "icicidirect": "icici"}
FUND = re.compile(r"\bnims?\b|margin|\bnii\b|interest income|\bg?n?npas?\b|bad loans?|non[- ]?performing|asset quality|\bpat\b|(?:net|quarterly|annual|yearly) profit|profit (?:after|before|growth|in|for|of|rise|fall|grow)|\bprofits?\b(?!.*\b(?:shares|sell|buy|bought)\b)|earnings|\beps\b|revenue|\bincome\b|deposits?\b|"
                  r"\badvances\b|\bloans?\b|lending|\bcasa\b|\bro[ae]\b|return on (?:equity|assets)|capital (?:adequacy|ratio)|\bcet|\btier\b|\blcr\b|liquidity|provision|slippage|credit (?:cost|growth)|cost[- ](?:to|income)|\bcosts?\b of|book value|valuation|\bp/|target price|price target|\btargets?\b|broker|analyst|\brating|motilal|\bidbi\b|anand rathi|"
                  r"icici direct|\bceo\b|\bcfo\b|\bmd\b|chairman|chief|management|leader|director|executive|bagchi|jagdishan|bharucha|chakraborty|vaidyanathan|puneet|rajiv|lawsuit|class[- ]action|dubai|difc|dfsa|\bat-?1\b|msrdc|governance|scandal|subsidiar|hdb\b|\bergo\b|\bamc\b|shareholding|who owns|promoter|\bfiis?\b|"
                  r"branch|\batms?\b|employee|staff|headcount|balance sheet|quarter|\bq[1-4]\b|\bfy ?'?\d\d|results?\b|dividend|floating|insurance|fcnr|rbi\b|repo|\bfees?\b|strength|weakness|\brisks\b|challenge|strategy|outlook|merger|segment|treasury|wholesale|retail|corporate|\bsme\b|mortgage|home loan|gold loan|"
                  r"business|auditor|consolidated|standalone|\bfiles?\b|\breports?\b|documents?\b|filing|crr\b|nifty valuation|monsoon|fund managers?", re.I)


def has(ticker: str | None) -> bool:
    return ticker == TICKER and (DIR / "passages.json").exists()


def _dir(ticker: str):
    return data.DATA / "files" / ticker.removesuffix(".NS")


@lru_cache(64)
def passages(ticker: str = TICKER) -> list[dict]:
    own = json.loads((DIR / "passages.json").read_text(encoding="utf-8")) if has(ticker) else []
    return own + _held(ticker)["passages"]


def _added(ticker: str) -> dict:
    p = _dir(ticker) / "added.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"documents": [], "passages": []}


RUPEE = re.compile(r"(?<![A-Za-z0-9])[HJ](?=\d{1,3}(?:,\d{2,3})+(?:\.\d+)?\b|\d+\.\d|\d+\s*(?:crore|lakh|billion|million|trillion)\b)|`\s?(?=\d)")      # some PDFs draw the rupee sign with a font in which it is the letter H or J, or a backtick; "H1 FY26" is left alone


@lru_cache(32)
def _parsed(path: str, changed: int) -> dict:
    d = json.loads(open(path, encoding="utf-8").read())
    return d | {"passages": [p | {"text": RUPEE.sub("₹", p["text"])} for p in d["passages"]]}


def _held(ticker: str) -> dict:
    """The same as _added, but kept in memory, because a long report takes a moment to load. For reading only."""
    p = _dir(ticker) / "added.json"
    return _parsed(str(p), p.stat().st_mtime_ns) if p.exists() else {"documents": [], "passages": []}


def documents(ticker: str) -> list[dict]:
    """Reports the user added for a company through the app."""
    return _held(ticker)["documents"]


def _save(ticker: str, d: dict) -> None:
    p = _dir(ticker) / "added.json"; p.parent.mkdir(parents=True, exist_ok=True); new = p.with_suffix(".tmp")
    new.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8"); os.replace(new, p); passages.cache_clear(); _index.cache_clear(); _others.cache_clear()


def _reader() -> str:
    here = shutil.which("pdftotext"); git = shutil.which("git")
    if here: return here
    for root in [os.path.dirname(os.path.dirname(git))] * bool(git) + ["C:/Program Files/Git"]:
        for sub in ("ucrt64", "mingw64", "."):
            if os.path.exists(f := os.path.join(root, sub, "bin", "pdftotext.exe")): return f
    raise ValueError("The program that reads PDFs, pdftotext, was not found. It comes with Git for Windows.")


UNIT = re.compile(r"(?:₹|`|\bRs\.?|\bINR\b|\bRupees\b|(?<![A-Za-z0-9])[HJ](?=\s*(?:in\b|cr|bi|mi|la))|(?<=\()C(?=\s+(?:in\b|cr|bi|mi|la)))\s*(?:\(?\s*in\s+)?(bn|billions?|mn|millions?|crores?|cr|lakhs?)\b|\bin\s+(?:₹|`|Rs\.?|INR|Rupees|[HJ])?\s*(billions?|millions?|crores?|lakhs?)\b", re.I)
THOUSAND = re.compile(r"(?:₹|`|\bRs\.?|\bINR|\bRupees|\b[HJ])?\s*\bin\s+(?:₹|`|Rs\.?|INR|Rupees)?\s*(?:['’‘`]\s?000s?\b|000s\b|thousands?\b)|(?:₹|`|\bRs\.?)\s*['’‘`]\s?000s?\b", re.I)
SAY = {"b": "billion", "m": "million", "c": "crore", "l": "lakh"}


def unit(page: str) -> str:
    """The unit a page's tables are in, from a heading such as "Rs Bn" or "(₹ in crore)". Nothing if there is none, or more than one."""
    u = {SAY[(m[1] or m[2])[0].lower()] for m in UNIT.finditer(page)} | ({"thousand"} if THOUSAND.search(page) else set()); return f"₹ {u.pop()}" if len(u) == 1 else ""


BROKERS = re.compile(r"\b(?:Axis Securities|SMIFS|Motilal Oswal|ICICI Direct|ICICI Securities|IDBI Capital|Anand Rathi|HDFC Securities|Kotak (?:Securities|Institutional Equities)|Nuvama|JM Financial|Emkay|Prabhudas Lilladher|PL Capital|Sharekhan|Geojit|Nirmal Bang|Elara|Centrum|Yes Securities|SBI Securities|Choice (?:Broking|Institutional Equities)|LKP Securities|Religare|Ventura|Systematix|Antique|Dolat|Equirus|Ambit|InCred|BOB Capital|Arihant|Way2Wealth|KR Choksey|KRChoksey|Edelweiss|Angel One|Philip ?Capital|Monarch Networth|LSEG|CLSA|Jefferies|Nomura|Goldman Sachs|Morgan Stanley|UBS|Citi Research|Macquarie|Bernstein)\b", re.I)


@lru_cache(256)
def _author(path: str, changed: int, doc: str) -> str | None:
    d = _parsed(path, changed); x = next((x for x in d["documents"] if x["id"] == doc), None)
    if not x or x["pages"] >= 60: return None      # a company's own report
    n = Counter(m[0].lower() for p in d["passages"] if p["file"] == doc for m in BROKERS.finditer(p["text"])).most_common(2)
    return next(m[0] for p in d["passages"] if p["file"] == doc for m in BROKERS.finditer(p["text"]) if m[0].lower() == n[0][0]) if n and n[0][1] >= 2 and (len(n) < 2 or n[0][1] >= 2 * n[1][1]) else None


def author(ticker: str, doc: str) -> str | None:
    """The broker that wrote an added report, if one is named in it far more often than any other."""
    p = _dir(ticker) / "added.json"; return _author(str(p), p.stat().st_mtime_ns, doc) if p.exists() else None


def with_unit(p: dict) -> str:
    """A table's rows, with the unit its page gives for them."""
    return p["text"] + (f"\n(Amounts of money in this table are in {p['unit']}.)" if p.get("unit") else "\n(The unit of the amounts in this table was not read.)" if "unit" in p else "")


CELL = re.compile(r"\(?[-+₹$]?\s?[\d,]*\.?\d+\)?\s?(?:%|x|bps)?|-{1,2}|n\.?a\.?|nm", re.I)


def _tables(page: str) -> list[str]:
    """Rows of figures, each written out with its own column names where the headings line up."""
    out, head, gap = [], [], 0
    for line in page.splitlines():
        c = [x.strip() for x in re.split(r"\s{2,}", line.strip()) if x.strip()]
        gap += bool(c)
        if gap > 4: head = []      # too far from its headings to be sure they still apply
        if len(c) > 2 and re.fullmatch(r"\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})\s?[.)]{0,2}", c[0], re.I) and re.search(r"[A-Za-z]{2}", c[1]): c = c[1:]      # a row's own number
        if len(c) < 2: continue
        nums = [x for x in c[1:] if CELL.fullmatch(x)]; dates = [x for x in c if re.search(r"(?:19|20)\d\d|\b[1-4]Q|\bQ[1-4]|FY ?'?\d\d|\d\d[EA]\b|yoy|qoq", x, re.I)]
        if len(dates) >= 2 and len(dates) >= len(c) - 1 - any(re.match(r"notes?\b|sch", x, re.I) for x in c):
            head, gap = dates, 0
        elif len(nums) >= 2 and len(nums) == len(c) - 1 and re.search(r"[A-Za-z]{2}", c[0]):
            if len(head) == len(nums) - 1 >= 2 and re.fullmatch(r"\d{1,2}(?:\.\d{1,2})?", nums[0]): nums = nums[1:]      # the number of a note to the accounts
            out.append(f"{c[0]}: " + ("; ".join(f"{h} {v}" for h, v in zip(head, nums)) if len(head) == len(nums) else "columns not identified, " + " | ".join(nums))); gap = 0
    return out


def read_pdf(raw: bytes, text: list | None = None) -> tuple[list[dict], int, int]:
    """A PDF's text as passages (paragraphs in reading order, and rows of figures), its number of pages, and how many of those have no text.
    The plain text of each page is put in `text`, if a list is given."""
    if not raw.startswith(b"%PDF"): raise ValueError("That file is not a PDF.")
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "in.pdf"); open(f, "wb").write(raw)
        def run(*a):
            try:
                r = subprocess.run([_reader(), *a, "-enc", "UTF-8", f, "-"], capture_output=True, timeout=600)
            except subprocess.TimeoutExpired:
                raise ValueError("Reading that PDF took too long.") from None
            if r.returncode: raise ValueError("That PDF could not be read. It may be damaged or protected by a password.")
            return r.stdout.decode("utf-8", "replace").split("\f")
        with ThreadPoolExecutor(2) as two:
            a, b = two.submit(run), two.submit(run, "-table"); prose, rows = a.result(), b.result()
    if prose and not prose[-1].strip(): prose = prose[:-1]      # the text ends with a page break
    if len(prose) > MAX_PAGES: raise ValueError(f"That PDF has {len(prose):,} pages. The limit is {MAX_PAGES:,}, so split it and add the parts one by one.")
    if sum(len(re.findall(r"[A-Za-z]{3,}", p)) for p in prose) < 40:
        raise ValueError("No readable text was found. The PDF is probably a scan made of pictures.")
    if text is not None: text += prose
    out = []
    for n, p in enumerate(prose, 1):
        block = ""
        for para in [re.sub(r"\s+", " ", x).strip() for x in re.split(r"\n\s*\n", p)]:
            w = re.findall(r"[A-Za-z]{3,}", para)
            if len(w) < 6 or len(w) < .35 * len(para.split()): continue
            for s in re.findall(r".{1,900}(?:\s|$)", para):
                if len(block) + len(s) > 1000 and block: out.append({"page": n, "title": "", "text": block.strip(), "kind": "text"}); block = ""
                block += " " + s
        if block.strip(): out.append({"page": n, "title": "", "text": block.strip(), "kind": "text"})
        r = _tables(rows[n - 1]) if n <= len(rows) else []
        out += [{"page": n, "title": "", "text": "\n".join(r[i:i + 25]), "kind": "table", "unit": unit(p)} for i in range(0, len(r), 25)]
    return out, len(prose), sum(not re.search(r"\w{3}", p) for p in prose)


def _describe(ticker: str, d: dict, P: list[dict], first: list[str], who: dict) -> dict:
    """What is kept about a report besides its text: is the company named in it, is it about another company of the group, and what counts in the forecast."""
    from core import signals
    name = [w for w in re.findall(r"[a-z]{3,}", data.companies().Name[ticker].lower()) if w not in ("limited", "ltd", "india", "the", "and", "company", "industries")]; text = " ".join(p["text"] for p in P).lower()
    d = {k: v for k, v in d.items() if k != "about"} | {"names_company": ticker.removesuffix(".NS").lower() in text or (bool(name) and name[0] in text)}
    if who["name"] and not who["listed"] and who["symbol"] == ticker: d["about"] = who["name"]
    d["says"] = signals.read(ticker, d["date"], list(enumerate(first[:5], 1)), [(p["page"], l) for p in P if p["kind"] == "table" for l in p["text"].splitlines()])
    return d


def _titled(title: str, name: str | None, listed: bool = True) -> str:
    """A report's name with the company's in front, if the report's own name does not say whose it is."""
    from core import header
    if not name: return title
    said, need = set(header._tokens(title.replace("_", " "))), header._short(name); return title if (need[0] in title.lower() if listed else said >= set(need)) else f"{name}: {title}"[:120]


def add(ticker: str, raw: bytes, title: str, date, file_name: str | None = None) -> dict:
    """Adds one report to a company. Returns how much was read, and whether the company is named in it.

    With `file_name`, the report goes to the company that its first pages and file name say it is about, whatever `ticker` is; `ticker` is used only if they do not say.
    "ticker" in the result is where it went, and "filed_by" is "header" if the report itself decided that."""
    from core import header
    date = pd.Timestamp(date)
    if date > data.CUTOFF: raise ValueError("Only reports dated up to 30 October 2026 can be added, so that nothing later reaches the assistant.")
    title = re.sub(r"\s+", " ", title).strip()[:80] or "Report"; first = []; P, pages, blank = read_pdf(raw, first)
    if (on := header.dated(first[0])) is not None and on > data.CUTOFF: raise ValueError(f"That report is dated {on.day} {on:%B %Y} on its first page. Only reports up to 30 October 2026 can be added.")
    who = header.whose(first, file_name) if file_name is not None else {"symbol": None, "name": None, "listed": False}; by = "header" if who["symbol"] else "choice"; ticker = who["symbol"] or ticker
    if who["symbol"]: title = _titled(title, who["name"], who["listed"])
    if not P: raise ValueError("No sentences or tables were found in that PDF.")
    d = _added(ticker); i = uuid.uuid4().hex[:8]
    if any(x["title"].lower() == title.lower() and x["date"] == str(date.date()) for x in d["documents"]): raise ValueError("A report with that name and date has already been added.")
    info = _describe(ticker, {"id": i, "title": title, "date": str(date.date()), "pages": pages, "blank": blank, "passages": len(P)}, P, first, who)
    d["documents"].append(info); d["passages"] += [p | {"id": f"{i}-{k}", "file": i, "source": title, "date": info["date"], "weight": 1.0} for k, p in enumerate(P)]; _save(ticker, d); _index(ticker)      # built now, so that the first question need not wait
    return info | {"ticker": ticker, "filed_by": by, "header_name": who["name"]}


def move(ticker: str, doc: str, to: str, about: str | None = None, date=None) -> dict:
    """Puts a report that was added to one company under another. `about` names a company of the group that is not listed itself. `date` corrects the report's date."""
    if to not in data.companies().index: raise ValueError("That company is not on the NSE list.")
    a, b = _added(ticker), _added(to); d = next(x for x in a["documents"] if x["id"] == doc); P = [p for p in a["passages"] if p["file"] == doc]
    if to == ticker or any(x["id"] == doc for x in b["documents"]): raise ValueError("The report is already there.")
    d = d | {"date": str(pd.Timestamp(date or d["date"]).date()), "title": _titled(d["title"], about, False)}; P = [p | {"source": d["title"], "date": d["date"]} for p in P]; first = defaultdict(str)
    for p in P: first[p["page"]] += p["text"] + "\n"
    d = _describe(to, d, P, [first[n] for n in range(1, 6)], {"symbol": to, "name": about, "listed": about is None}); b["documents"].append(d); b["passages"] += P
    _save(to, b); remove(ticker, doc); _index(to)      # saved in its new place before it is taken from the old one
    return d


def group(question: str) -> str | None:
    """The stock under which reports on a company named in the question are kept, if that company is not listed itself, such as ICICI Securities."""
    from core import header
    q = " " + " ".join(header._tokens(question)) + " "; root = _dir(TICKER).parent
    for f in sorted(root.glob("*/added.json")) if root.exists() else []:
        t = f.parent.name.removesuffix(".NS") + ".NS"
        for d in documents(t):
            if d.get("about") and f" {' '.join(header._short(d['about']))} " in q: return t
    return None


def use_in_forecast(ticker: str, doc: str, on: bool) -> None:
    """Lets one report's figures count in the forecast, or not."""
    d = _added(ticker); _save(ticker, d | {"documents": [x | ({"forecast": bool(on)} if x["id"] == doc else {}) for x in d["documents"]]})


def remove(ticker: str, doc: str) -> None:
    d = _added(ticker); _save(ticker, {"documents": [x for x in d["documents"] if x["id"] != doc], "passages": [p for p in d["passages"] if p["file"] != doc]})
    if re.fullmatch(r"[0-9a-f]{8}", doc): (_dir(ticker) / f"{doc}.words.json").unlink(missing_ok=True)


@lru_cache(4)
def _table(name: str) -> pd.DataFrame:
    x = pd.read_csv(DIR / f"{name}.csv"); return x.assign(**{c: pd.to_datetime(x[c]) for c in ("date", "ended", "known") if c in x})


def events(ticker: str) -> pd.DataFrame:
    """Dated company events from the files, with where each one comes from."""
    if not has(ticker):
        return pd.DataFrame(columns=["date", "title", "what_happened"])
    e = _table("events"); return e.assign(what_happened=e.what_happened + " (" + e.source + ", page " + e.page.astype(str) + ")")[["date", "title", "what_happened"]]


def quarters(ticker: str) -> pd.DataFrame | None:
    return _table("quarters") if has(ticker) else None


def targets(ticker: str) -> pd.DataFrame | None:
    return _table("targets") if has(ticker) else None


# ---------- search ----------

def words(s: str) -> list[str]:
    s = re.sub(r"\bq([1-4])\s*-?\s*fy\s*'?\s*(?:20)?(\d\d)e?\b", r" q\1fy\2 q\1 fy\2 ", s.lower()); s = re.sub(r"\bfy\s*'?\s*(?:20)?(\d\d)e?\b", r" fy\1 ", s)
    for rx, to in SAME:
        s = rx.sub(to, s)
    out = []
    for w in re.findall(r"[a-z][a-z0-9]*|\d{4}", s):
        if w in COMMON or len(w) < 2: continue
        for end in ("ings", "ing", "ies", "ed", "es", "s"):
            if len(w) > len(end) + 3 and w.endswith(end) and not w.endswith("ss"): w = w[:-len(end)] + ("y" if end == "ies" else ""); break
        out.append(w)
    return out


RULES = hashlib.md5(repr(([(r.pattern, b) for r, b in SAME], sorted(COMMON), RUPEE.pattern)).encode()).hexdigest()      # a saved word count is only good for the rules it was made with


def _counts(ticker: str) -> list[Counter]:
    """Word counts for every passage. Those of added reports are saved beside them, because counting 2,000 pages takes several seconds."""
    P = passages(ticker); count = lambda L: [Counter(words(p["title"] + " ") * 2 + words(p["text"])) for p in L]; added = {d["id"] for d in documents(ticker)}
    out = count([p for p in P if p["file"] not in added])      # passages() lists these first
    for d in documents(ticker):
        L = [p for p in P if p["file"] == d["id"]]; f = _dir(ticker) / f"{d['id']}.words.json"
        try:
            s = json.loads(f.read_text(encoding="utf-8")); s = s["counts"] if s["rules"] == RULES and len(s["counts"]) == len(L) else None
        except (OSError, ValueError, KeyError, TypeError):
            s = None
        if s is None:
            s = count(L); new = f.with_suffix(".tmp")
            try: new.write_text(json.dumps({"rules": RULES, "counts": s}, ensure_ascii=False), encoding="utf-8"); os.replace(new, f)
            except OSError: pass      # it is counted again next time
        out += [Counter(c) for c in s]
    return out


@lru_cache(16)
def _index(ticker: str = TICKER):
    D = _counts(ticker)
    own = len(D) - len(_held(ticker)["passages"]); L = D[:own] or D      # words and lengths are judged by the supplied files, if there are any, whatever long reports are added
    df = Counter(w for d in L for w in d); n = len(L); size = np.array([sum(d.values()) for d in D], float); rare = math.log(1 + (n + .5) / .5)
    return D, defaultdict(lambda: rare, {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}), size / size[:len(L)].mean()


@lru_cache(32)
def _others(ticker: str) -> frozenset:
    """Added reports that hardly name the company, such as the stock exchange's own annual report, when another one is clearly about it."""
    name = next((w for w in re.findall(r"[a-z0-9]{3,}", data.companies().Name[ticker].lower()) if w not in ("the", "india", "indian")), ticker[:-3].lower()); P = _held(ticker)["passages"]; share = {}
    for d in documents(ticker):
        L = [p for p in P if p["file"] == d["id"]]; share[d["id"]] = sum(name in p["text"].lower() for p in L) / max(1, len(L))
    return frozenset(i for i, s in share.items() if s < .02) if any(s >= .05 for s in share.values()) else frozenset()


CITED = re.compile(r"(?:\b(?:according to|as per|based on|stated in|in|from|per|of)\s+)?(?:\b(?:the|its|their|this|hdfc bank'?s?)\s+)?\b(?:integrated annual|annual|integrated) reports?\b(?:\s+(?:of|for))?(?:\s*(?:fy ?'?\d\d(?:\d\d)?|20\d\d(?:\s?[-–/]\s?\d\d(?:\d\d)?)?))?", re.I)


def _cited(question: str, ticker: str) -> tuple[dict | None, str]:
    """The added report a question names as its source, and the question without that name, which would otherwise match every page heading."""
    m, own = CITED.search(question), _own_words(ticker); named = [d for d in documents(ticker) if _named_in(question, d) - own]
    if not (m or named) or not (d := _which(question, ticker)) or not (named or d["pages"] >= 60): return None, question
    rest = CITED.sub(" ", question)
    if named: rest = re.sub(re.escape(d["title"]), " ", rest, flags=re.I)
    rest = re.sub(r"\b(?:according to|as per|based on)\b", " ", rest, flags=re.I)
    return (d, rest) if set(words(rest)) - own else (d, question)


AMOUNT = re.compile(r"₹\s?[\d,.]+(?: lakh)?(?: crore| billion| million)?|\b[\d,]+(?:\.\d+)?\s?(?:crore|billion|%|per cent)")
FIGURES = re.compile(r"how (?:much|many|big|large)|\btotal\b|what (?:was|were|is|are) (?:the |its )?|figure|amount", re.I)


def _beside(text: str, q: list[str]) -> bool:
    """Does an amount stand right next to all the words asked about, as in "Profit after tax: ₹74,671.30 crore"?"""
    q = {w for w in q if w != "total" and not DATE.fullmatch(w)}
    return bool(q) and any(q <= set(words(text[max(0, m.start() - 32):m.end() + 22])) for m in AMOUNT.finditer(text))


def _own_words(ticker: str) -> set:
    """The words of a company's name, and its symbol: a report called "ICICIBANK-IN" is not asked for by name whenever the stock is."""
    return set(words(data.companies().Name[ticker])) | set(words(ticker[:-3].lower()))


def _named_in(question: str, d: dict) -> set:
    """The words of a report's name that a question uses, leaving out those that any report could have."""
    return set(words(question.replace("_", " "))) & set(words(d["title"].replace("_", " "))) - {"annual", "report", "integrated", "result", "2025", "2026", "fy26", "fy25"}


def _row_named(p: dict, q: list[str]) -> bool:
    """Is there a row of figures with exactly the name asked about, such as "Total income"?"""
    q = {w for w in q if not DATE.fullmatch(w) and not re.fullmatch(r"(?:fy|q)\d+\w*", w)}; return bool(q) and p["kind"] == "table" and any(set(words(re.sub(r"\([^)]*\)", " ", x.split(":")[0]))) == q for x in p["text"].splitlines())


def search(question: str, k: int = 5, ticker: str = TICKER, skip=()) -> list[dict]:
    """The passages that best match a question (BM25 word matching), best first, with a score. `skip` holds the ids of added reports to leave out."""
    if not passages(ticker):
        return []
    asked = question; source, question = _cited(question, ticker); q = list(dict.fromkeys(words(question))); D, idf, size = _index(ticker); P = passages(ticker)
    if not q:
        return []
    who = [f for w, f in WHO.items() if w in q]; q = [w for w in q if w not in WHO] or q      # a broker's name says where to look, not what for
    if k >= 4 and len(P) > 1500 and not has(ticker): k += 2      # a long report has more places to look
    apart = {d["id"] for d in documents(ticker) if d["id"] in _others(ticker) and not _named_in(question, d)}      # about someone else, and not asked for by name
    kin = {d["id"] for d in documents(ticker) if d.get("about") and not (_named_in(question, d) - _own_words(ticker))}      # about another company of the group
    ours = len(P) - len(_held(ticker)["passages"]); asks = [w for w in q if w not in _own_words(ticker)]
    old = bool(re.search(r"\b2025\b|\bfy25\b|q1 ?-?fy ?26", question, re.I)); out = []
    for i, p in enumerate(P):
        if p["file"] in skip: continue
        s = sum(idf[w] * (.4 if DATE.fullmatch(w) else 1) * D[i][w] * 2.2 / (D[i][w] + 1.2 * (.4 + .6 * size[i])) for w in q if w in D[i])
        if s:
            s *= p["weight"] * (.4 if p["file"] in apart else .6 if p["file"] in kin else 1) * (2 if p["file"] in who else 1) * (1.4 if old and p["file"] == "icici" else 1) * (2.5 if i >= ours and p["kind"] == "table" and _row_named(p, asks) else 1); out.append((s, i))
    out.sort(key=lambda x: (-x[0], x[1])); own = len(P) - len(_held(ticker)["passages"]); good = lambda L, n: [x for x in L[:n] if x[0] >= .35 * L[0][0]]
    a, b = [x for x in out if x[1] < own], [x for x in out if x[1] >= own]
    one = {source["id"]} if source else set()
    if source and source.get("about"):      # "ICICI Securities' revenue" names a company, not one of its reports, unless the report's own words are used too
        kinds = [d for d in documents(ticker) if d.get("about") == source["about"]]; plain = set(words(source["about"])) | _own_words(ticker)
        if not _named_in(asked, source) - plain: one = {d["id"] for d in kinds}
    if source and (c := [x for x in out if P[x[1]]["file"] in one]):
        if FIGURES.search(question): c = sorted(((s * (1.8 if P[i]["kind"] == "text" and _beside(P[i]["text"], q) else 1), i) for s, i in c), key=lambda x: (-x[0], x[1]))
        top = good(c, max(k, 7)) + good([x for x in out if P[x[1]]["file"] not in one], 1) * (k > 3)
    elif a and b and k > 1:      # files that were checked by hand keep their places, and come first unless an added report fits far better
        top = good(a, k) + good(b, 3) if a[0][0] >= .6 * b[0][0] else good(b, 3) + good(a, k)
    else: top = good(out, k)
    return [P[i] | {"score": round(float(s), 2), "text": _rows(P[i], q, idf)} for s, i in top]


def _rows(p: dict, q: list[str], idf: dict, most: int = 7) -> str:
    """Only the rows of a table that the question is about, so that a small model is not given forty rows to misread."""
    L = p["text"].splitlines()
    if p["kind"] != "table" or len(L) <= most:
        return p["text"]
    s = [sum(idf.get(w, 0) for w in set(words(x.split(":")[0])) if w in q) for x in L]
    keep = sorted(sorted(range(len(L)), key=lambda i: -s[i])[:most]) if max(s) else range(most)
    return "\n".join(L[i] for i in keep if not max(s) or s[i] > 0)


APP = re.compile(r"\bhow (?:many pages|large|big|long)\b.*\bcan\b|\b(?:page|size) limit\b|\b(?:your|this|the|which|what) (?:ai |forecast |prediction )?models?\b|\bapp\b|\bgbm\b|\babm\b|heston|merton|arima|garch|regime|hybrid|backtest|simulat", re.I)
PRICE = re.compile(r"forecast|predict|\bprice (?:on|in|by|today|tomorrow|now)|today'?s? price|latest price|current price|\b(?:open|close|closed|closing|high|low|volume)\b|full history|score ?-?(?:sheet|card)|next (?:week|month|year)|\d+ *(?:shares|days?|weeks?|months?)\b|\bbuy\b|\bsell\b|volatil", re.I)


# ---------- a given page, or a summary, of a report the user added ----------

PAGE = re.compile(r"\b(?:pages?|pg\.?)\s*(?:no\.?|number)?\s*(\d{1,3}(?:,\d{3})|\d{1,4})(?:\s*(?:-|–|to|and|through|till)\s*(?:page\s*)?(\d{1,3}(?:,\d{3})|\d{1,4}))?\b", re.I)
REPORT = r"\b(?:reports?|files?|documents?|pdfs?|filings?)\b"
SUMMARY = re.compile(rf"\b(?:summar\w+|overview|gist|key points|main points|highlights|takeaways)\b.*{REPORT}|{REPORT}.*\b(?:summar\w+|overview|gist|key points|main points|highlights|takeaways)\b|what (?:does|do|is in) .*{REPORT}(?: say| contain| cover)?\s*\??$", re.I)
KEY = "revenue profit growth margin outlook strategy risk demand order dividend debt cash capacity expansion guidance"


def _which(question: str, ticker: str) -> dict | None:
    """The added report a question means: the one whose name it uses, or else the newest."""
    d = documents(ticker); own = _own_words(ticker); q = set(words(question)) - own; hit = [len(q & (set(words(x["title"])) - own - {"report"})) for x in d]
    if re.search(r"\b(?:annual|integrated)\b", question, re.I) and not any(_named_in(question, x) - own for x in d):      # "the annual report": the longest one that is about this company
        if a := [x for x in d if x["id"] not in _others(ticker) and x["pages"] >= 60]: return max(a, key=lambda x: (not x.get("about"), x["date"][:4], x["pages"]))
    if not d or (has(ticker) and not max(hit)): return None      # HDFC Bank also has its supplied files, so the report must be named
    return max(zip(hit, d, range(len(d))), key=lambda x: (x[0], not x[1].get("about"), x[1]["date"], x[2]))[1]


def direct(question: str, ticker: str | None) -> dict | None:
    """The text of the pages asked for, or passages from the whole length of a report for a summary. None if the question asks for neither."""
    if not ticker or APP.search(question) or re.search(r"trend report", question, re.I): return None
    m = PAGE.search(question); s = not m and (SUMMARY.search(question) or re.search(r"\b(?:summar\w+|overview|gist|key points|main points|highlights|takeaways)\b", question, re.I) and any(_named_in(question, d) - _own_words(ticker) for d in documents(ticker)))
    if not (m or s) or not (d := _which(question, ticker)): return None
    P = [p for p in passages(ticker) if p["file"] == d["id"]]; base = {"company": data.companies().Name[ticker], "report": f"{d['title']}, {pd.Timestamp(d['date']):%d %B %Y}, {d['pages']:,} pages"}
    if m:
        a = int(m[1].replace(",", "")); b = max(a, int((m[2] or m[1]).replace(",", "")))
        if not 1 <= a <= d["pages"]: return base | {"passages": [], "note": f"This report has {d['pages']:,} pages, so there is no page {a:,}. Say so."}
        got, room = [], 12000      # what a local model can take in at once
        for p in (p for p in P if a <= p["page"] <= b):
            if len(p["text"]) > room: break
            got.append(p); room -= len(p["text"])
        else: p = None
        note = "This is the text of the page asked for." if b == a else f"This is the text of pages {a:,} to {min(b, d['pages']):,}."
        if p: note = f"Only the text up to page {p['page']:,} fits in one answer, and that page may be cut short. Say so, and suggest asking for fewer pages at a time."
        if not got: note = "No sentences or tables could be read there. It may be blank or a picture. Say so."
        return base | {"passages": got, "note": note}
    D = _index(ticker)[0]; idf = _index(ticker)[1]; at = {id(p): i for i, p in enumerate(passages(ticker))}; T = [p for p in P if p["kind"] == "text"] or P; key = words(KEY); n = min(10, len(T)); got = []
    for part in np.array_split(np.arange(len(T)), n):      # the best passage of each tenth, so that the end of a long report counts as much as its start
        got.append(max((T[i] for i in part), key=lambda p: sum(idf.get(w, 0) for w in key if w in D[at[id(p)]])))
    return base | {"passages": got, "note": f"These are {len(got)} passages picked from across the report's {d['pages']:,} pages, not all of it. Summarise only these, give page numbers, and say it is based on selected passages."}


def covers(question: str, ticker: str | None) -> bool:
    """Do the reports added for a company plainly deal with this question? Then they are searched even if it names no financial topic."""
    if not ticker or not documents(ticker) or APP.search(question) or PRICE.search(question): return False
    q = set(words(question)) - _own_words(ticker) - {ticker.removesuffix(".NS").lower()}
    return len(q) > 1 and any(len(q & set(words(p["text"]))) >= max(2, .6 * len(q)) for p in search(question, 3, ticker))


def direct_text(r: dict) -> str:
    """Basic mode: the pages or passages themselves."""
    if not r["passages"]: return f"**{r['report']}**\n\n" + r["note"].replace(" Say so.", "")
    out = "\n\n".join(f"**Page {p['page']:,}**\n\n" + ("\n".join(f"- {x}" for x in p["text"].splitlines()) if p["kind"] == "table" else p["text"]) for p in r["passages"])
    return f"**{r['report']}**\n\n{out}" + ("\n\n*These passages were picked from across the report. They are not all of it.*" if "picked" in r["note"] else "\n\n*Not everything you asked for fits in one answer. Ask for fewer pages at a time.*" if r["note"].startswith("Only") else "")


def relevant(question: str) -> bool:
    """Should the passages be looked up for this question? Yes, unless it is plainly about the models or a price."""
    return not APP.search(question) and (asks(question) or not PRICE.search(question)) and bool(search(question, 1))


def asks(question: str) -> bool:
    """Is this about the company's business, results, people or analysts, rather than its share price record or the models?"""
    if re.search(r"\d+ *(shares|stocks|units|qty)|\b(buy|bought|sell) \d", question, re.I):
        return False
    return bool(FUND.search(re.sub(r"\bhdfc (bank|life|ergo|securities)\b", " ", question, flags=re.I)))


def where(p: dict) -> str:
    return f"{p['source']}, {pd.Timestamp(p['date']):%d %B %Y}, page {p['page']}"


def shown(P: list[dict]) -> list[dict]:
    return [{"source": where(p), **({"title": p["title"]} if p["title"] else {}), "text": with_unit(p)} for p in P]


def lookup(question: str, k: int = 5) -> dict:
    """What the assistant's tool returns."""
    r = search(question, k)
    return {"company": "HDFC Bank", "passages": shown(r),
            "note": "From documents the user supplied, none later than 30 October 2026. FY27 runs from April 2026 to March 2027, and Q2 FY27 is July to September 2026. ₹1 billion is ₹100 crore. Figures marked estimate are analysts' opinions. IDBI Capital's pages 2 to 4 report what the bank's management said on its results call." if r else "The six files say nothing about this. Say so."}


def answer(question: str) -> str | None:
    """Basic mode: the best matching passages themselves, with their sources."""
    r = search(question)
    if not r or r[0]["score"] < 2:
        return None
    top = [p for p in r if p["kind"] == "checked" and p["score"] >= .7 * r[0]["score"]]      # a checked summary reads better than a cut paragraph
    r = top[:1] + [p for p in r[:1] if not top or p["id"] != top[0]["id"]]
    row = lambda p: "\n".join(f"- {x}" for x in p["text"].splitlines()) if "\n" in p["text"] else p["text"]
    return "**What the supplied files say about HDFC Bank**\n\n" + "\n\n".join((f"**{p['title']}**\n\n" if p["title"] else "") + f"{row(p)}\n\n*Source: {where(p)}*" for p in r)


# ---------- what the analysts' targets add to the forecast ----------

@lru_cache(8)
def view(ticker: str, more: tuple = ()) -> dict | None:
    """Turns the current 12-month targets into a small change in assumed yearly growth.

    Past targets in the files are compared with the price a year later. Today's targets are lowered by the average miss, then weighed against
    the models' own growth estimate by how uncertain each one is. `more` holds targets from reports the user added (date, name, price). All prices are from on or before 30 October 2026."""
    if not has(ticker):
        return None
    from core import record, service as S
    from core.models import TAU
    T, h, p = targets(ticker), record.hist(ticker).Close.loc[:data.CUTOFF], S.params(ticker)
    now = T[(T.date > data.CUTOFF - pd.DateOffset(months=3))].sort_values("date").groupby("broker").tail(1)
    if more: now = pd.concat([now, pd.DataFrame([{"date": pd.Timestamp(d), "broker": b, "target": x} for d, b, x in more])], ignore_index=True)
    old = T[T.date + pd.DateOffset(years=1) <= data.CUTOFF]; old = old.assign(later=[float(h.loc[:d + pd.DateOffset(years=1)].iloc[-1]) for d in old.date]); old["miss"] = np.log(old.later / old.target)
    m = old.groupby(old.date.dt.to_period("M")).miss.mean()      # targets set in the same month share one outcome, so they count once
    bias, spread = float(m.mean()), float(m.std(ddof=1)); claimed = float(np.log(now.target / p.s0).mean()); adjusted = claimed + bias
    own = TAU ** 2 * (1 - p.weight); w = own / (own + spread ** 2 * (1 + 1 / len(m)))      # uncertainty of the models' estimate against that of the targets
    return {"now": now, "past": old, "claimed": claimed, "bias": bias, "spread": spread, "adjusted": adjusted, "weight": w, "before": p.mu_log, "shift": w * (adjusted - p.mu_log), "after": p.mu_log + w * (adjusted - p.mu_log), "cases": len(m)}


def drift(ticker: str, days: int) -> np.ndarray | None:
    """The extra log growth per day; a 12-month target says nothing about later days, so it stops after a year."""
    v = view(ticker)
    return None if v is None else np.where(np.arange(days) < 252, v["shift"] / 252, 0.0)
