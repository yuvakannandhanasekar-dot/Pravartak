"""Live reads: latest price, economy moves and headlines. None of this feeds model calibration."""
from __future__ import annotations
import html, logging, re, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
import pandas as pd

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
FACTOR_TICKERS = {"Nifty 50": "^NSEI", "Brent crude": "BZ=F", "USD/INR": "INR=X", "Gold": "GC=F", "US 10-year yield": "^TNX", "India VIX": "^INDIAVIX"}

RULES = [  # headline words -> (category, direction). First match wins.
    ("Fraud and governance", "down", r"fraud|scam|whistleblow|forensic|accounting (gap|lapse|irregular)|indict|bribe|money launder|\bED raid|short.?seller|siphon"),
    ("Financial distress", "down", r"default(s|ed)?\b|insolven|bankrup|moratorium|\bNCLT\b|debt restructur"),
    ("Deal collapse", "down", r"(merger|deal|acquisition|talks).{0,30}(called off|collapse|scrap|terminated|falls? through)"),
    ("Regulatory action", "down", r"(sebi|rbi|cci|usfda|us fda|regulator|supreme court|high court|\bnclat\b).{0,60}(ban|bar|penalt|fine|restrict|warning|show.?cause|notice|order|probe|curb|observ)|import alert|form 483"),
    ("Tax and policy", "down", r"(tax|gst|cess|duty|levy).{0,25}(hike|rais|increase|demand|notice)"),
    ("Management change", "down", r"(ceo|cfo|md|managing director|chairman|chief executive).{0,30}(resign|quit|steps? down|exit|ouster)"),
    ("Results shock", "down", r"(profit|earnings|revenue|margin|q[1-4]).{0,40}(fall|drop|declin|slump|miss|plunge|down|weak|loss)"),
    ("War and geopolitics", "up", r"ceasefire|truce|peace deal"),
    ("War and geopolitics", "down", r"\bwar\b|missile|air ?strike|strait of hormuz|invasion|military strike"),
    ("Trade and tariffs", "up", r"trade deal|tariff (cut|pause|relief)"),
    ("Trade and tariffs", "down", r"tariff"),
    ("Interest rates", "down", r"(rate hike|raises? (repo|rates))"),
    ("Pandemic", "down", r"pandemic|covid|lockdown|new variant"),
    ("Global sell-off", "down", r"global (sell-?off|rout)|market (crash|rout)|bloodbath"),
]


def classify(title: str):
    for cat, d, rx in RULES:
        if re.search(rx, title, re.I):
            return cat, d
    return None, None


def headlines(company: str, limit: int = 15) -> pd.DataFrame:
    name = re.sub(r"\b(limited|ltd\.?)\b", "", company, flags=re.I).strip()
    q = urllib.parse.quote(f'"{name}" share when:30d')
    req = urllib.request.Request(f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en", headers={"User-Agent": "Mozilla/5.0"})
    root = ET.fromstring(urllib.request.urlopen(req, timeout=8).read())
    rows = []
    for it in root.iter("item"):
        t = html.unescape(it.findtext("title") or "")
        c, d = classify(t)
        rows.append({"Date": pd.to_datetime(it.findtext("pubDate"), utc=True).tz_localize(None), "Headline": t, "Type": c, "Direction": d, "Link": it.findtext("link")})
    df = pd.DataFrame(rows, columns=["Date", "Headline", "Type", "Direction", "Link"])
    return df.sort_values("Date", ascending=False).head(limit).reset_index(drop=True)


def since_cutoff(ticker: str) -> pd.Series:
    """Closes after 30 October 2026, for display and as a starting price only."""
    import yfinance as yf
    h = yf.Ticker(ticker).history(start="2026-10-31", auto_adjust=False)["Close"].dropna()
    h.index = h.index.tz_localize(None).normalize()
    return h.astype(float)


def latest_price(ticker: str):
    """(price, date) of the latest close or trade, or None."""
    h = since_cutoff(ticker)
    return (float(h.iloc[-1]), h.index[-1]) if len(h) else None


def factor_moves_to_cutoff(sessions: int = 5) -> pd.DataFrame:
    """The same table from the stored data, ending on 30 October 2026."""
    from core import data
    m = data.macro().loc[:data.CUTOFF]; rows = []
    for n in (n for n in FACTOR_TICKERS if n in m):
        s = m[n].dropna(); a, b = s.iloc[-1 - sessions], s.iloc[-1]
        rows.append({"Factor": n, "Now": float(b), "Move": float(b - a) if n == "US 10-year yield" else float(100 * (b / a - 1)), "As of": s.index[-1]})
    return pd.DataFrame(rows)


def factor_moves(sessions: int = 5) -> pd.DataFrame:
    import yfinance as yf
    d = yf.download(list(FACTOR_TICKERS.values()), period="1mo", progress=False, threads=4)["Close"]
    rows = []
    for n, t in FACTOR_TICKERS.items():
        s = d[t].dropna() if t in d else pd.Series(dtype=float)
        if len(s) > sessions:
            a, b = s.iloc[-1 - sessions], s.iloc[-1]
            rows.append({"Factor": n, "Now": float(b), "Move": float(b - a) if n == "US 10-year yield" else float(100 * (b / a - 1)), "As of": s.index[-1]})
    return pd.DataFrame(rows)
