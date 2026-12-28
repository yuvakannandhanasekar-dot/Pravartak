"""Questions to offer after an answer. They are chosen by rules, not written by the AI model, so they appear at once and are all of kinds the assistant can answer."""
from __future__ import annotations
import re

# topic: (what gives it away in a question, what to offer next, best first). {s} is the stock's symbol.
WORTH, YEAR = "What could {s} be worth in 6 months?", "What could {s} be worth in 1 year?"
PROFIT, DAY = "If I buy 100 shares of {s} and sell in 6 months, what is my profit?", "What is the best day to sell {s} in the next 6 months?"
PAST, LAST, CRUDE = "What problems hit {s} in the past?", "What happened to {s} in 2025?", "What happens to {s} if crude oil rises 10%?"
RIGHT, BEST, WORK = "How accurate are the forecasts?", "Which model is best over 6 months?", "How do the models work?"
RISE, CALM, DIARY = "Which stocks have the highest chance of a rise?", "Which stocks are the calmest over 1 year?", "What does my diary say?"
NEWS, RESULTS, TARGETS, ABOUT = "What is the latest news on {s}?", "What were the latest quarterly results of {s}?", "What are analysts' targets for {s}?", "What does {s} do?"
RISKS, SUMMARY, HISTORY = "What are the main risks for {s}?", "Summarise the report on {s}", "Show the full history of {s}"
TOPICS = [
    ("diary", r"\bdiary\b", [RIGHT, BEST, WORTH, RISE]),
    ("accuracy", r"\baccura\w+|\bwhich model\b|\bbest model\b|\bhow (?:good|reliable)\b|how do the models|\bmodels? work", [BEST, RIGHT, DIARY, WORK, WORTH]),
    ("stocks", r"\bwhich stocks?\b|\btop \d+\b|\bstocks (?:with|have|that)\b|\bcalmest\b|\bhow many stocks\b", [CALM, RISE, WORTH, RIGHT, NEWS]),
    ("planner", r"\bprofit\b.*\bsell\b|\bsell\b|\bbuy\b|\bi bought\b|\bbreak.?even\b|\bmy (?:profit|loss)\b", [DAY, YEAR, PROFIT, RIGHT, TARGETS]),
    ("forecast", r"\bworth\b|\bforecast|\bpredict|\breach\b|\bchance\b", [PROFIT, DAY, YEAR, RIGHT, TARGETS]),
    ("events", r"\bproblems?\b|\bevents?\b|\bif\b.*\b(?:rises?|falls?|war|crude|rate)\b|\bcrash\w*|\bhow did\b|\bhistory\b|\bin (?:19|20)\d\d\b", [CRUDE, LAST, PAST, NEWS, WORTH]),
    ("results", r"\bresults?\b|\bprofits?\b|\brevenue\b|\bsales\b|\bdebt\b|\bmargins?\b|\bdividends?\b|\bnpa\b|\bquarter", [TARGETS, RISKS, SUMMARY, NEWS, WORTH, LAST]),
    ("company", r"\bceo\b|\bdoes\b|\bwho\b|\bowns?\b|\bproducts?\b|\bbusiness\b|\bemployees?\b", [RESULTS, NEWS, RISKS, SUMMARY, TARGETS, WORTH]),
    ("news", r"", [RESULTS, TARGETS, RISKS, SUMMARY, PAST, WORTH, ABOUT]),
]
NEEDS = {x: "App pages" for x in (WORTH, YEAR, PROFIT, DAY, PAST, LAST, CRUDE, RIGHT, BEST, WORK, RISE, CALM, DIARY)} | {x: "Web" for x in (NEWS, RESULTS, TARGETS, ABOUT)} | {x: "My files" for x in (RISKS, SUMMARY)}
BASIC = [WORTH, PAST, HISTORY, RIGHT, WORK, RESULTS, ABOUT]      # what the App data mode answers


def topic(q: str) -> str: return next(n for n, rx, _ in TOPICS if re.search(rx, q, re.I))


def after(question: str, symbol: str, asked: list[str] = (), reads: list[str] | None = None, own_files: bool = False, most: int = 4) -> list[str]:
    """Up to `most` questions that follow on from the last one. `reads` holds the sources the Stock agent may use, or is None for the other modes. Nothing already asked is offered again."""
    first = dict((n, L) for n, _, L in TOPICS)[topic(question)]; rest = [x for x in NEEDS if x not in first]
    if reads is None: ok = lambda x: x in BASIC; rest += [HISTORY]
    else:
        mine = own_files and "My files" in reads; ok = lambda x: mine if NEEDS[x] == "My files" or x in (RESULTS, TARGETS) and mine else NEEDS[x] in reads
        if mine: L = [x for x in (*first, SUMMARY, RISKS, RESULTS, TARGETS) if x in (SUMMARY, RISKS, RESULTS, TARGETS)]; first = list(dict.fromkeys(L))[:2] + first      # questions the user's own files answer come first
        first = list(dict.fromkeys(first)); rest = [x for x in rest if x not in first]
    key = lambda s: re.sub(r"\W+", " ", s.lower()).strip(); done = {key(a) for a in [*asked, question]}
    return [y for x in first + rest if ok(x) and key(y := x.format(s=symbol)) not in done][:most]
