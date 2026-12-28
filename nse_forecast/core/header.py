"""Whose report is this? Reads the company's name from a report's first pages and its file name, so that the report is filed under the right stock.

It is done by rules, not by a language model, so the same report always goes to the same place. Names that a report mentions for other reasons (the broker that
wrote it, the exchange it was sent to, other banks) lose because they are not in the title, the file name and on page after page.
A company that is not listed itself, such as ICICI Securities, goes to the listed company of the same group that the report names as its owner."""
from __future__ import annotations
import re
from collections import Counter, defaultdict
from functools import lru_cache
import pandas as pd
from core import data

DROP = ("limited", "ltd", "the")
GENERIC = frozenset("india indian national bharat hindustan shree shri sri new the united general global international first standard asian eastern western southern northern central star sun royal modern universal".split())
OWNER = re.compile(r"holding company|parent|subsidiar|promoter|wholly[- ]owned|holding\b", re.I)
SENT_TO = re.compile(r"phiroze|dalal|exchange plaza|listing (?:department|dept|compliance)|corporate relationship", re.I)
ROLE = re.compile(r"^\W*(?:principal |statutory |joint )*(?:bankers?|registrars?|auditors?|promoters?|peers?|lead managers?|trustees?|custodians?|depositor(?:y|ies)|share transfer|competitors?)\b", re.I)      # a line that names companies for another reason
TAG = re.compile(r"\b([A-Z][A-Z0-9&\-]{1,19})-IN\b|\b(?:NSE(?: code| symbol)?|symbol|scrip(?: code| id)?|ticker)\s*[:\-–]\s*([A-Z][A-Z0-9&\-]{1,19})\b", re.I)
UNLISTED = re.compile(r"\b((?:[A-Z][\w.'’\-]*|\([A-Z][\w ]*\)|&|and|of)(?:[ \t]+(?:[A-Z][\w.'’\-]*|\([A-Z][\w ]*\)|&|and|of)){0,6})[ \t]+(?:Limited|LIMITED|Ltd\b|LTD\b)")
ENOUGH, CLEAR = 6.0, 1.4      # the points a company needs, and how far it must be ahead of the next one


def _tokens(s: str) -> list[str]: return re.findall(r"[a-z0-9]+", re.sub(r"['’]s\b", "", s).lower().replace("&", " and "))


@lru_cache(1)
def _names() -> dict[str, list[tuple[list[str], str, bool]]]:
    """Every listed company's name by its first word, longest first: (words, symbol, is it the whole name). The first two words count if no other name starts with them."""
    from core import service as S
    out, c = defaultdict(list), data.companies(); full = {t: [w for w in _tokens(n) if w not in DROP] for t, n in c.Name.items()}; two = Counter(tuple(w[:2]) for w in full.values())
    for t, w in full.items():
        if not w: continue
        out[w[0]].append((w, t, True))
        if w[-1] == "company": out[w[0]].append((w[:-1], t, True))
        if len(w) > 2 and two[tuple(w[:2])] == 1 and w[1] not in ("and", "of") and len(w[0] + w[1]) > 6: out[w[0]].append((w[:2], t, False))
    known = {tuple(w) for w in full.values()}
    for a, t in S.ALIAS.items():      # former and everyday names
        if t in c.index and len(w := _tokens(a)) and tuple(w) not in known and (len(w) > 1 or len(w[0]) > 4): out[w[0]].append((w, t, len(w) > 1))
    return {k: sorted(v, key=lambda x: -len(x[0])) for k, v in out.items()}


def _find(w: list[str]) -> list[tuple[int, str]]:
    """Listed companies named in a list of words, with their places. The longest name that fits is taken."""
    N, out, i = _names(), [], 0
    while i < len(w):
        for n, t, whole in N.get(w[i], ()):
            if w[i:i + len(n)] == n and (len(n) > 1 or w[i + 1:i + 2] in (["limited"], ["ltd"]) or len(n[0]) > 4 and not _plain(n[0])):
                out.append((i, t)); i += len(n) - 1; break
        i += 1
    return out


@lru_cache(4096)
def _plain(w: str) -> bool:
    """An ordinary word, which on its own says nothing about a company."""
    from core import assistant as A
    return w in GENERIC or w in A.EVERYDAY or w in A.K.vocabulary()


def _short(name: str) -> tuple: return tuple(w for w in _tokens(name) if w not in DROP)


def whose(pages: list[str], file_name: str = "") -> dict:
    """{"symbol": the stock to file a report under, "name": the company it is about, "listed": is that company itself listed}. Symbol is None if it is not clear."""
    c = data.companies(); score: dict = defaultdict(float); label = {}
    title = re.sub(r"[_\-.]+", " ", re.sub(r"(?i)\.pdf$", "", file_name)); first = pages[0] if pages else ""; early = pages[:5]
    tw = _tokens(title); joined = {t[:-3].lower(): t for t in c.index if len(t) > 7}
    for t in {t for _, t in _find(tw)} | {joined[w] for w in tw if w in joined and not _plain(w)}: score[t] += 6.5
    for t in {(m[1] or m[2]).upper() + ".NS" for m in TAG.finditer(first)}:
        if t in c.index: score[t] += 6
    seen = Counter()
    for n, p in enumerate(early):
        p = "\n".join(l for l in p.splitlines() if not (ROLE.search(l) or re.search(r"\bBSE\b|stock exchange", l, re.I) and (SENT_TO.search(p) or re.search(r"\blisted\b|\bNSE\b", l)))); w = _tokens(p); hit = _find(w)
        for i, t in hit:
            seen[t] += 1
            if n == 0: score[t] += 3 * (t not in label); label.setdefault(t, i)
    place = lambda i: 4 if i < 5 else 2.5 if i < 15 else 1 if i < 60 else 0      # nearer the top is more likely the title
    for t, i in label.items(): score[t] += place(i)
    # names that end in "Limited" but are not listed here
    other: dict = {}; k = 0
    for n, p in enumerate(early):
        for m in UNLISTED.finditer(re.sub(r"[ \t]+", " ", p)):
            s = _short(m[1])
            if len(s) < 2 or _find(list(s) + ["limited"]) or "exchange" in s: continue
            other.setdefault(s, (m[0].strip(), n, len(_tokens(p[:m.start()])))); seen[s] += 1
    for s, (_, n, i) in other.items():
        if n == 0: score[s] += 3 + place(i)
        if " ".join(s) in " ".join(tw): score[s] += 6.5
    top = [(i, t) for t, i in label.items()] + [(i, s) for s, (_, n, i) in other.items() if n == 0]
    if top and min(top, key=lambda x: x[0])[0] < 60: score[min(top, key=lambda x: x[0])[1]] += 2
    if re.search(r"corporate identi\w+ number|\bCIN\b", first, re.I):      # an official form or report cover prints the company's registration number beside its name
        if top: score[min(top, key=lambda x: x[0])[1]] += 4
    whole = [" " + " ".join(_tokens(p)) + " " for p in pages]
    for x in list(score):      # on how many of the pages is it named
        n = [x] if isinstance(x, tuple) else [tuple(v) for L in _names().values() for v, t, _ in L if t == x]
        share = sum(any(f" {' '.join(v)} " in p for v in n) for p in whole) / max(1, len(whole)); score[x] += min(seen[x], 6) * .4 + 5 * share * min(1, (len(whole) - 1) / 4)
    if not score: return _throughout(pages)
    order = sorted(score, key=lambda x: -score[x]); a = order[0]; b = score[order[1]] if len(order) > 1 else 0
    if score[a] < ENOUGH or score[a] < CLEAR * b: return _throughout(pages)
    if not isinstance(a, tuple): return {"symbol": a, "name": c.Name[a], "listed": True}
    return {"symbol": _owner(a, pages), "name": _tidy(other[a][0]), "listed": False}


def _throughout(pages: list[str]) -> dict:
    """For a report whose first pages are pictures: the listed company that is named on far more of its pages than any other."""
    n = Counter(t for p in pages for t in {t for _, t in _find(_tokens(p))}); top = n.most_common(2); c = data.companies()
    if len(pages) < 10 or not top or top[0][1] < .2 * len(pages) or len(top) > 1 and top[0][1] < 3 * top[1][1]: return {"symbol": None, "name": None, "listed": False}
    return {"symbol": top[0][0], "name": c.Name[top[0][0]], "listed": True}


def _owner(name: tuple, pages: list[str]) -> str | None:
    """The listed company with the same first word that the report most often names beside words such as "holding company"."""
    if _plain(name[0]) or len(name[0]) < 3: return None
    near = Counter()
    for p in pages:
        w = _tokens(p)
        for i, t in _find(w):
            if data.companies().Name[t].lower().split()[0] == name[0] and OWNER.search(" ".join(w[max(0, i - 25):i + 25])): near[t] += 1
    return near.most_common(1)[0][0] if near else None


def _tidy(s: str) -> str: return " ".join(w if len(w) <= 5 and w.isupper() and w not in ("BANK", "LIFE", "AND", "OF", "TUBES", "TYRES", "LTD") else w.capitalize() if w.isupper() else w for w in s.split())


MON = "jan feb mar apr may jun jul aug sep oct nov dec".split()
DATED = re.compile(r"\b(?:report date|date of (?:the )?report|dated?)\s*[:\-–]?\s*(?:(20\d\d)-([a-z]{3})[a-z]*-(\d\d?)|(\d\d?)(?:st|nd|rd|th)?[\s\-]+([a-z]{3})[a-z]*\.?,?[\s\-]+(20\d\d)|([a-z]{3})[a-z]*\.?\s+(\d\d?),?\s+(20\d\d))\b", re.I)


def dated(first: str) -> pd.Timestamp | None:
    """The day printed on the first page after words such as "Report date"."""
    for m in DATED.finditer(first):
        y, mo, d = (m[1], m[2], m[3]) if m[1] else (m[6], m[5], m[4]) if m[4] else (m[9], m[7], m[8])
        try: return pd.Timestamp(int(y), MON.index(mo.lower()) + 1, int(d))
        except ValueError: continue
    return None
