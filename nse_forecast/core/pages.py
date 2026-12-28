"""What the app's own pages show or calculate, as passages the stock agent can answer from.

Covers Forecast, Profit planner, Accuracy, All stocks, Diary, and Events and drivers. Every figure comes from the same functions and settings
as the page, so the two agree. Python reads the dates, amounts and conditions in the question and does the arithmetic; Qwen only words the
result. Nothing here writes to the diary or changes a forecast."""
from __future__ import annotations
import json, re, time
from functools import lru_cache
import numpy as np
import pandas as pd
from core import data, diary, events as E, files, knowledge as K, live, planner, record, service as S, signals
from core.models import MODELS

NUM = r"(\d[\d,]*(?:\.\d+)?)"
RS = r"(?:₹|rs\.?|inr|rupees)?\s*"
EVENTS = [("Fraud and governance", r"fraud|scam|scandal|governance|whistle"), ("Financial distress", r"distress|insolven|bankrup|debt default|\bdefaults?\b"), ("Deal collapse", r"(?:deal|merger|acquisition)\b.*(?:collaps|fail|fall|called off|cancel)|deal collapse"),
          ("Management change", r"management change|(?:ceo|chief executive|cfo|chairman|md)\b.*(?:resign|quit|leav|left|exit|change|step)"), ("Regulatory action", r"regulat|\bsebi\b|usfda|\bpenalty\b|\bban(?:ned)?\b"), ("Results shock", r"(?:bad|poor|weak|disappointing|shock\w*) (?:quarterly )?(?:results?|earnings)|results? shock"),
          ("Tax and policy", r"\btax(?:es)? (?:hike|rise|change|and policy|increase)|\bgst (?:hike|rise)"), ("Election", r"election"), ("Financial crisis", r"financial crisis|2008 crisis"), ("Global sell-off", r"sell-?off|market crash|global crash"), ("Interest rates", r"interest rates?|rate hike|repo rate"),
          ("Pandemic", r"pandemic|covid|lockdown"), ("Policy shock", r"policy shock|demoneti"), ("Trade and tariffs", r"tariff|trade (?:war|deal)"), ("War and geopolitics", r"\bwar\b|geopolit|ceasefire|missile|invasion")]
GOOD = re.compile(r"\bgood\b|positive|favou?rable|ceasefire|peace|trade deal|relief|\bcut\b", re.I)
FACTOR = {"Brent crude": r"crude|brent|\boil\b", "USD/INR": r"rupee|usd|dollar", "Gold": r"\bgold\b", "US 10-year yield": r"yields?\b|us 10", "Nifty 50": r"nifty|the market|sensex"}
FUTURE = re.compile(r"\b(?:forecast\w*|predict\w*|projection|projected)\b|\b(?:will|could|might|would|can|going to)\b.{0,60}\b(?:worth|price|reach|trade|cost|be in|be on|be at|be by|go|rise|fall|double|hit|touch|cross|close|drop|gain|lose)\b|\bprice\b.{0,40}\b(?:tomorrow|next (?:week|month|year)|(?:in|after) (?:\d+|a|one|two|three|six) (?:days?|weeks?|months?|years?))\b|\bchances? (?:of|that|it)\b|\bprobability\b|\blikely range\b|\b80% range\b", re.I)
PLAN = re.compile(rf"profit planner|\b\d[\d,]* *(?:shares|stocks|units|qty)\b|\b(?:buy|bought|sell|purchase[d]?) \d[\d,]*\b(?! *(?:%|st\b|nd\b|rd\b|th\b|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|days?|weeks?|months?|years?))|\binvest(?:ed|ing|ment of)?\b.{{0,15}}{RS}\d|\b(?:net )?(?:profit|loss)\b.{{0,40}}\bif i\b|\bif i\b.{{0,60}}\b(?:buy|sell|hold|invest|bought|sold)\b|break-?even|\b(?:best|better|right|good) (?:day|time|date)s?\b|\bwhen (?:should|to|do i|can i)\b.{{0,20}}\b(?:buy|sell|exit|book)|\bbrokerage\b|\bstamp duty\b|stop[ -]?loss|\bprofit target\b|\d ?% (?:net )?(?:profit|gain|return|loss)\b", re.I)
ACCURACY = re.compile(r"accura\w*|back-?test\w*|\bhow (?:good|reliable|often right|well)\b.{0,40}\b(?:model|forecast|prediction|app|you|they|blend)|typical errors?|\berrors?\b|right direction|(?:in|inside|within) (?:the |their |its )?(?:80% )?range|beat (?:the )?no[- ]change|\bno[- ]change\b|calibrat\w*|\bunseen\b|\bblend\b|newer models|\btrust\b.{0,25}\b(?:model|forecast|prediction|app)|(?:which|what|best|worst) (?:is the )?(?:best |worst )?model\b|do (?:industry trends|annual results|accounts) help", re.I)
DIARY = re.compile(r"\bdiary\b|\b(?:saved|locked|my) (?:forecast|prediction)s?\b|\b(?:forecast|prediction)s?\b.{0,40}\b(?:scored|waiting|came? true|turn(?:ed)? out)\b|ready to score", re.I)
MANY = re.compile(r"\ball stocks\b|\bscreener\b|\b(?:which|what|list|show|top|best|find|name|how many|safest|riskiest|calmest|give|are there)\b.*\b(?:stocks|shares|companies|industry|industries|sectors?)\b|\bstocks (?:under|below|above|over|with|that|priced)\b|\b(?:calmest|safest|riskiest)\b", re.I)
RANK = re.compile(r"\ball stocks\b|screener|chance|probab|volatil|risk|safe|calm|jumpy|stable|predict|forecast|\brise\b|\bfall\b|\bgain\b|upside|downside|bad case|good case|worst case|best case|potential|model|traded|turnover|liquid|\breturns?\b", re.I)
JUST = re.compile(r"\b(?:today|yesterday|this week|52-week|news|headlines?|hit|fell|rose|gained|lost)\b", re.I)
ECONOMY = re.compile(r"econom\w*|\bmacro\w*|crude|brent|\boil\b|rupee|\busd\b|dollar|\bgold\b|\byields?\b|\bvix\b|\bdrivers?\b|\bfactors?\b|sensitiv\w*|\bbeta\b|\bnifty\b.{0,25}\b(?:falls?|rises?|drops?|gains?)\b.{0,12}\d", re.I)
PAST = re.compile(r"\b(?:problems?|shocks?|scandals?|crises|crisis|sudden|setbacks?|troubles?|biggest (?:one-day |daily )?(?:fall|drop|crash|rise|jump|move)s?|worst (?:day|crash)|crash\w*|past events?|event history|events? (?:that )?(?:hit|affected|happened))\b|what happened\b.{0,30}\b(?:19|20)\d\d", re.I)
TREND = re.compile(r"\b(?:2026 trend|trend (?:in|of|for) 2026|in 2026|during 2026|year so far|so far this year|this year|since january|october alone|trend report)\b|(?:compared|against|versus|vs) (?:the )?nifty|worst fall", re.I)
DRIFT = re.compile(r"\bdrift\b|\b(?:how|what)\b.{0,40}\b(?:react\w*|move[ds]?|affect\w*|impact\w*|effect|happens?|respond\w*)\b|\bevents?\b|\bimpact\b|\bif\b|\bafter\b|\bwhat about\b", re.I)
ALSO = re.compile(r"\bnews\b|headline|analyst|broker(?!age)|\btarget price|results?\b(?! (?:shock|help))|dividend|\bceo\b|chairman|promoter|revenue|\bsales\b|valuation|market cap|\bp/?e\b|what does .* do\b|report\b(?<!trend report)|\bfiles?\b|announce|should i|worth buying|tell me about|overview|everything", re.I)
WIDE = re.compile(r"tell me about|\boverview\b|should i (?:buy|sell|hold|invest)|worth buying|good (?:investment|buy)|everything (?:about|on)", re.I)
HOW = re.compile(r"\b(?:how|why|explain|mean(?:s|ing)?|difference|define|does|do|is|are|can)\b|what (?:is|are|does|do)\b", re.I)
TOPIC = re.compile(r"\b(?:garch|regimes?|markov|hmm|lightgbm|kalman|models?|gbm|abm|heston|merton|arima|brownian|simulat\w+|monte carlo|algorithm|parameters?|calibrat\w+|accura\w+|backtest\w*|dataset|data source|median|percentile|trained|retrain|volatil\w+|machine learning|bad case|good case|cut-?off|stamp duty|charges|forecasts?|predictions?|drift|diary|profit planner|this app|the app|rag)\b|\bhybrid\b.{0,20}\bmodel|\b(?:who|what) are you\b", re.I)
AGAIN = re.compile(r"^\W*(?:and|also|then|now|what about|how about|same|instead|with|for|in|by|on|after)\b", re.I)
INDUSTRY = {"Information Technology": r"\bIT\b|(?i:software|\btech\b|technology)", "Financial Services": r"(?i:\bbanks?\b|banking|financ|nbfc|insurance)", "Healthcare": r"(?i:pharma|health|hospital|drug)", "Automobile and Auto Components": r"(?i:\bautos?\b|automobile|car makers?)", "Fast Moving Consumer Goods": r"(?i:fmcg|consumer goods)", "Oil Gas & Consumable Fuels": r"(?i:oil (?:and|&) gas|fuel|energy)", "Realty": r"(?i:real ?estate|realty|property)",
            "Metals & Mining": r"(?i:metals?|mining|steel)", "Power": r"(?i:\bpower\b|electricity)", "Chemicals": r"(?i:chemical)", "Capital Goods": r"(?i:capital goods|defen[cs]e|engineering)", "Telecommunication": r"(?i:telecom)", "Construction Materials": r"(?i:cement|construction material)", "Construction": r"(?i:construction(?! mat)|infra)", "Consumer Durables": r"(?i:durables|electronics)", "Consumer Services": r"(?i:consumer services|retail|hotels?)", "Textiles": r"(?i:textile)", "Media Entertainment & Publication": r"(?i:\bmedia\b|entertainment)", "Services": r"(?i:logistics|shipping)"}
WORDS = {"a": 1, "an": 1, "one": 1, "next": 1, "two": 2, "couple of": 2, "three": 3, "four": 4, "five": 5, "six": 6, "nine": 9, "ten": 10, "twelve": 12, "eighteen": 18}

rs = lambda x, k=2: f"{'-' if x < 0 else ''}₹{abs(x):,.{k}f}"
pc = lambda x, k=1: "not measured" if x is None or pd.isna(x) else f"{round(x, k) + 0.:+.{k}f}%"
day = lambda d: f"{pd.Timestamp(d).day} {pd.Timestamp(d):%B %Y}"
result = lambda x: f"a net {'loss' if x < 0 else 'profit'} of {rs(abs(x), 0)}"
_n = lambda s: float(s.replace(",", ""))
_name = lambda t: f"{data.companies().Name[t]} ({t[:-3]})"


def _bare(q: str, tickers: list[str]) -> str:
    """The question without the companies' names, so that Indian Oil is not taken for a question about oil."""
    for t in tickers: q = re.sub(rf"\b(?:{'|'.join(re.escape(w) for w in [t[:-3], *data.companies().Name[t].split()[:3]] if len(w) > 2)})\b", " ", q, flags=re.I)
    return q


def wanted(q: str, tickers: list[str] = [], today=None) -> list[str]:
    """Which pages a question is about: forecast, planner, accuracy, stocks, diary, events, topic."""
    b = _bare(q, tickers); today = pd.Timestamp(today or pd.Timestamp.today()).normalize(); out = []
    if DIARY.search(b): out.append("diary")
    many = bool(MANY.search(b) and RANK.search(b) and (not JUST.search(b) or re.search(r"predict|forecast|chance|volatil|model", b, re.I))) and not ACCURACY.search(b)
    if ACCURACY.search(b): out.append("accuracy")
    if many: out.append("stocks")
    if PLAN.search(b): out.append("planner")
    factor, event = _factor(b), _event(b)
    if re.search(r"\b(?:each|every|all|which|kinds? of|types? of)\b.*\bevents?\b|\bdrift (?:after|caused|from)", b, re.I) or event and re.search(r"\b(?:react|respond|affect|impact|drift|move)\w*|\bif\b", b, re.I) or not re.search(r"\b(?:news|headlines?|announce\w*)\b", b, re.I) and (ECONOMY.search(b) or PAST.search(b) and not re.search(r"\b(?:today|yesterday|this week|this month)\b", b, re.I) or TREND.search(b) and not re.search(r"\b(?:results?|revenue|sales|dividend|profits?)\b", b, re.I) or event and DRIFT.search(b)): out.append("events")
    soon = _dates(b, today)[1] and re.search(r"\b(?:worth|price|close|value|trade)\b.*\b(?:in|after|within|next)\b", b, re.I); past = re.search(r"\b(?:was|were|did|closed|opened)\b", b, re.I)
    ahead = [d for d in _dates(b, today)[0] if d > today]
    if not out or out == ["events"]:
        if (FUTURE.search(b) and not factor) or soon and not past or ahead and not past and re.search(r"price|worth|close|value|trad|where|range|level", b, re.I) or WIDE.search(b): out.append("forecast")
    if TOPIC.search(b) and HOW.search(b) and (not out or "accuracy" in out or "diary" in out or out == ["forecast"] and not (tickers and re.search(r"\b(?:will|could|worth)\b", b))) or re.search(r"^\W*(?:hi|hello|hey|help)\b\W*$|what can (?:you|this|i) (?:do|ask)", q, re.I): out.append("topic")
    if re.search(r"\b(?:weather|rain|cricket|football|ipl match|world cup|movie|lottery|horoscope|recipe)\b", b, re.I): return []
    return out


def _dates(q: str, today: pd.Timestamp) -> tuple[list[pd.Timestamp], list[pd.DateOffset]]:
    """(dates written in the question, lengths of time ahead)."""
    D = [d if k == "day" else d + pd.offsets.MonthEnd(0) for d, k in record.dates(q, today)]
    if re.search(r"\btomorrow\b", q, re.I): D.append(today + pd.Timedelta(days=1))
    if re.search(r"(?:end of (?:the|this) year|year[- ]end)\b", q, re.I): D.append(pd.Timestamp(today.year, 12, 31))
    if not D: D += [pd.Timestamp(int(y), 12, 31) for y in re.findall(r"\b(?:in|by|end of|until|till|during) (20\d\d)\b", q) if int(y) > today.year]
    L = []
    for m in re.finditer(rf"(?<!past )(?<!last )(?<!previous )\b(\d+|{'|'.join(WORDS)})[ -]*(day|week|month|year)s?\b(?! (?:ago|high|low|volat|error))", q, re.I):
        n = WORDS.get(m[1].lower()) or int(m[1])
        if 0 < n < 800: L.append(pd.DateOffset(**{m[2].lower() + "s": n}))
    if re.search(r"\bhalf (?:a )?year\b", q, re.I): L = [pd.DateOffset(months=6)]
    return D, L


def _event(q: str) -> tuple[str, str] | None:
    """The kind of event a question names, if the app has past cases of it."""
    for c, rx in EVENTS:
        if re.search(rx, q, re.I):
            d = "up" if GOOD.search(q) and (c, "up") in E.scenarios() else "down"
            return (c, d) if (c, d) in E.scenarios() else None
    return None


def _factor(q: str) -> tuple[str, float] | None:
    """An economy move given in the question, such as "if crude rises 10%", as (factor, move)."""
    for f, rx in FACTOR.items():
        if m := re.search(rf"(?:{rx})[^.?]{{0,30}}?\b(rise|gain|jump|climb|up|increase|strengthen|appreciat|fall|drop|declin|down|lose|crash|weaken|depreciat|slip)\w*\b[^.?\d]{{0,12}}(\d+(?:\.\d+)?)\s*(%|per ?cent|percent|points?)", q, re.I):
            x = float(m[2]) * (-1 if re.match(r"fall|drop|declin|down|lose|crash|weaken|depreciat|slip", m[1], re.I) else 1)
            return f, -x if f == "USD/INR" and re.search(r"rupee", m[0], re.I) and not re.search(r"dollar|usd", m[0], re.I) else x
    return None


@lru_cache(64)
def _since(t: str, bucket: int) -> pd.Series: return live.since_cutoff(t)


def _start(t: str, latest: bool = True) -> tuple[float, pd.Timestamp]:
    """The price and day a forecast begins from, chosen as on the pages. HDFC Bank always begins on 30 October 2026."""
    if latest and not files.has(t):
        try:
            if len(h := _since(t, int(time.time() // 300))): return float(h.iloc[-1]), h.index[-1]
        except Exception: pass
    return S.params(t).s0, data.CUTOFF


@lru_cache(4)
def _run(t: str, end, price: float, start, sc, k: float) -> dict: return S.run(t, end, price, start, 4000 if (end - start).days < 400 else 2400, sc, k)


def _p(page: str, title: str, text: str, t: str | None = None, date=None, score: float = 1.0) -> dict:
    return {"origin": "app", "kind": "app", "title": f"{page} page: {title}", "text": text, "publisher": "This app", "url": "", "page": None, "date": pd.Timestamp(date) if date is not None else None, "retrieved": pd.Timestamp.now(), "score": score, "symbol": t}


def _short(t: str) -> str | None:
    return None if t in S.modelled().index else f"{_name(t)} has under 120 days of price history, too little to forecast."


def _what_if(q: str) -> tuple[tuple[str, str] | None, float]:
    sc = _event(q) if re.search(r"\bif\b|suppose|assum\w+|in case|scenario|with an?\b|happens?|were to|event", q, re.I) else None
    m = re.search(r"(\d+) ?% (?:event )?strength|strength (?:of |at |to )?(\d+)", q, re.I); return sc, min(2., max(.25, float(m[1] or m[2]) / 100)) if m else 1.


def _row(x: dict) -> str: return f"predicted close {rs(x['Predicted close'])} ({pc(x['Change %'])}), likely range {rs(x['Low (10%)'])} to {rs(x['High (90%)'])}, chance of a rise {x['Chance of rise %']:.0f}%"


def _forecast(q: str, t: str, today: pd.Timestamp, latest: bool) -> list[dict]:
    if s := _short(t): return [_p("Forecast", _name(t), s, t)]
    D, L = _dates(q, today); ends = list(dict.fromkeys([*D, *(today + x for x in L)]))[:4]; s0, d0 = _start(t, latest); out = []; sc, k = _what_if(q)
    if ends and max(ends) <= data.CUTOFF: return [_p("Forecast", _name(t), f"The app only forecasts days after {day(data.CUTOFF)}. {', '.join(map(day, ends))} came before that, so there is no forecast for it.", t)]
    if any(data.CUTOFF < e <= d0 for e in ends): s0, d0 = S.params(t).s0, data.CUTOFF      # a day that has passed can still be forecast from 30 October
    last = d0 + pd.DateOffset(years=2); asked = [e for e in ends if e > d0] or [d0 + pd.Timedelta(days=90)]
    level = re.search(rf"\b(?:reach|hit|touch|cross|above|below|under|over|beyond|exceed|fall to|rise to|go to|get to|worth)\w*\s+{RS}{NUM}(?!\s*(?:%|per ?cent|days?|weeks?|months?|years?|shares?|[-/]))\b(?!%)", q, re.I)
    for e in asked:
        try: r = _run(t, min(e, last), s0, d0, sc, k)
        except ValueError: out.append(_p("Forecast", _name(t), f"{day(e)} has no trading day after the start, {day(d0)}, so there is nothing to forecast.", t)); continue
        T = S.on_day(r, -1); D_ = r["dates"]; x = r["all"]; a = T.iloc[-1]
        text = f"For {_name(t)} on {day(D_[-1])}, starting from {rs(r['s0'])} on {day(d0)}" + (", its latest price" if d0 > data.CUTOFF else ", the last price the models learned from") + ".\n"
        if D_[-1].normalize() != e.normalize(): text += f"({day(e)} is not a trading day or is past the two-year limit, so this is the nearest day that can be forecast.)\n" if ends else ""
        if not ends: text += "No date was asked for, so this is 90 days ahead, as on the page.\n"
        if L: text += f"The length of time asked for is counted from today, {day(today)}.\n"
        if sc: i = r["impact"]; text += f"This is a what-if, not a forecast: it adds the average past move after {E.label(*sc).lower()}, at {100 * k:.0f}% strength ({pc(i['d1'])} on the day, {pc(i['d5'])} after 5 days, {pc(i['d21'])} after 21 days, from {i['past_cases']} past case{'s' if i['past_cases'] != 1 else ''} across {i['compared_with']}).\n"
        text += f"All models blended (Average of all, the headline forecast): {_row(a)}.\nThe likely range holds 8 in 10 simulated prices. The bad case is {rs(a['Low (10%)'])} and the good case is {rs(a['High (90%)'])}.\n"
        if level:
            v = _n(level[1]); up = v >= r["s0"]; hit = (x[:, 1:] >= v if up else x[:, 1:] <= v).any(axis=1)
            text += f"Chance the close on {day(D_[-1])} is above {rs(v)}: {100 * float((x[:, -1] > v).mean()):.0f}%. Chance it is below: {100 * float((x[:, -1] < v).mean()):.0f}%. Chance the close {'rises' if up else 'falls'} to {rs(v)} at least once by then: {100 * float(hit.mean()):.0f}%.\n"
        text += "By model:\n" + "\n".join(f"- {y['Model']}: {_row(y)}" for y in T.iloc[:-1].to_dict("records"))
        idx = range(1, len(D_)) if len(D_) <= 12 else [i for i in range(1, len(D_)) if i == len(D_) - 1 or D_[i].month != D_[i + 1].month]
        if len(asked) == 1: text += "\nPath, all models blended (low, middle, high):\n" + "\n".join(f"- {day(D_[i])}: {', '.join(rs(v) for v in np.percentile(x[:, i], [10, 50, 90]))}" for i in idx)
        if D_[-1] <= today and not files.has(t):
            try:
                h = _since(t, int(time.time() // 300)); h = h[h.index <= D_[-1]]
                if len(h): text += f"\nReal close on {day(h.index[-1])}: {rs(h.iloc[-1])}, which was {'inside' if a['Low (10%)'] <= h.iloc[-1] <= a['High (90%)'] else 'outside'} the likely range. The models never saw it."
            except Exception: pass
        if v := r["files"]: text += f"\n{'Three' if len(v['now']) == 3 else len(v['now'])} brokers' targets from the supplied files ({', '.join(f'{b.broker} {rs(b.target, 0)}' for b in v['now'].itertuples())}) change assumed growth from {100 * v['before']:+.1f}% to {100 * v['after']:+.1f}% a year, with {100 * v['weight']:.0f}% of the weight."
        if v := r["added"]: text += "\n" + signals.text(v)
        out.append(_p("Forecast", f"{t[:-3]} on {day(D_[-1])}", text + "\nIn past tests the blend did not beat assuming no change in price, so the range matters more than the single price.", t, d0))
    if re.search(r"\bwhy\b|volatil|growth|drift|jump|regime|garch|arima|heston|merton|hybrid|parameter|setting|learn|calm|swing", q, re.I): out.append(_learned(t))
    return out


def _learned(t: str) -> dict:
    from core.advanced import STATES
    p = S.params(t); h = f"middle three-month prediction from 30 October {100 * np.expm1(p.hybrid['q'][1][2]):+.1f}%, with half the weight in the blend" if p.hybrid else "not available for this stock"
    return _p("Forecast", f"what the models learned from {t[:-3]}", f"""Learned from {_name(t)}'s prices up to 30 October 2026.
Growth: its own past three years gave {100 * p.raw_mu_log:+.1f}% a year, which gets {100 * p.weight:.0f}% of the weight. The market's ten-year growth of {100 * data.market_mu():.1f}% gets the rest. Assumed growth is {100 * p.mu_log:+.1f}% a year.
Volatility: {100 * p.sigma:.0f}% a year.
Merton jumps: about {p.lam:.1f} unusually large days a year, averaging {100 * p.mu_j:+.1f}%.
Heston: volatility is now {100 * p.v0 ** .5:.0f}% and is pulled towards {100 * p.theta ** .5:.0f}%.
ARIMA order: {p.arma['order']}{', a random walk, so no pattern in past prices was worth using' if p.arma['order'] == (0, 1, 0) else ''}.
GARCH: a typical daily swing is now {100 * p.garch['now'] ** .5:.1f}%, against {100 * p.garch['long'] ** .5:.1f}% in the long run.
Regime on 30 October 2026: {', '.join(f"{100 * v:.0f}% {k.lower()}" for k, v in zip(STATES, p.regime['now']))}.
Machine-learning hybrid: {h}.""", t, data.CUTOFF, .8)


def _get(rx: str, q: str) -> float | None:
    m = re.search(rx, q, re.I); v = next((g for g in m.groups() if g), None) if m else None; return _n(v) if v else None


def trade(q: str, today: pd.Timestamp, d0: pd.Timestamp) -> dict:
    """The planner's inputs as written in a question, with the page's defaults for the rest and a note of what was assumed."""
    D, L = _dates(q, today); note = []; own = _get(rf"\b(?:buy|bought|buying|purchased?)\b(?:(?!\bsell|\bsold|\bexit)[^.?]){{0,45}}?(?:\bat|\bfor|@)\s*{RS}{NUM}(?![\d,.]*\s*(?:%|shares|days?|weeks?|months?|years?|lakh|crore|k\b|[-/]))|\b(?:buy|buying|purchase|cost|my) price (?:is |was |of |= ?|: ?)?{RS}{NUM}", q)
    qty = _get(rf"{NUM}\s*(?:shares?|stocks?|units?|qty)\b|\b(?:quantity|qty)(?: of| is|:)?\s*{NUM}|\b(?:buy|bought|sell|purchased?|hold|own) {NUM}\b(?!\s*(?:%|st\b|nd\b|rd\b|th\b|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|days?|weeks?|months?|years?|lakh|crore|k\b|rupees))", q)
    m = re.search(rf"\binvest\w*\b(?: of)?[^.?\d]{{0,12}}{RS}{NUM}\s*(lakhs?|crores?|k\b|thousand)?|(?:₹|\brs\.?\s*|\binr\s*){NUM}\s*(lakhs?|crores?|k\b|thousand)?\s*(?:worth|in\b|into)", q, re.I); cash = None
    if m and not qty: cash = _n(m[1] or m[3]) * {"l": 1e5, "c": 1e7, "k": 1e3, "t": 1e3}.get((m[2] or m[4] or " ")[0].lower(), 1)
    first = max(today, d0) if d0 > data.CUTOFF else d0; buy, sell = None, None
    past = [d for d in D if d < first]; ahead = sorted(d for d in D if d >= first)
    if len(ahead) > 1: buy, sell = ahead[0], ahead[-1]
    elif ahead: buy, sell = (ahead[0], None) if re.search(r"\b(?:buy|bought|purchase)\b(?:(?!\bsell|\bsold).)*$", q[:max(0, _where(q, ahead[0]))], re.I) and (L or not re.search(r"\bsell|\bsold|\bby\b|\buntil\b|\btill\b", q, re.I)) else (None, ahead[0])
    if buy is None: buy = first
    if L and sell is None: sell = max(buy, today) + L[-1]
    if sell is None: sell = max(buy, first) + pd.Timedelta(days=180); note.append("no sell date was given, so 180 days, as on the page")
    pct = _get(r"([\d.]+)\s*%\s*(?:net )?(?:profit|gain|target|return|rise|up\b|loss|stop|fall|drop)|(?:profit|gain|target|rises?|up|return|stop[ -]?loss|falls?|drops?|loss|lose)\D{0,14}?([\d.]+)\s*%", re.sub(r"(?:brokerage|tax|stt)\D{0,20}[\d.]+\s*%|[\d.]+\s*%\s*(?:brokerage|stt|tax)", " ", q, flags=re.I))
    level = _get(rf"\b(?:sell|sold|exit|target)\b[^.?]{{0,25}}?(?:\bat|\breach\w*|\bhits?|\bof|@)\s*{RS}{NUM}(?![\d,.]*\s*(?:%|shares|days?|weeks?|months?|years?|[-/]))", q)
    c = planner.Costs(); fee = _get(r"brokerage\D{0,20}?([\d.]+)\s*%|([\d.]+)\s*%\s*brokerage", q); stt = _get(r"(?:\bstt\b|transaction tax)\D{0,15}?([\d.]+)\s*%", q)
    if fee is not None: c.brokerage_pct = min(fee, 2.5)
    if stt is not None: c.stt_pct = min(stt, 1.)
    return {"qty": int(qty) if qty else None, "cash": cash, "own": own, "buy": buy, "sell": sell, "past": past[0] if past and re.search(r"bought|purchased|\bbuy", q, re.I) else None, "target": pct, "level": level, "costs": c, "notes": note}


def _where(q: str, d: pd.Timestamp) -> int:
    """Where in the text a date's day or month is written."""
    m = re.search(rf"\b0?{d.day}(?:st|nd|rd|th)?\b|\b{d:%b}[a-z]*\b|{d:%Y-%m-%d}|tomorrow", q, re.I); return m.start() if m else len(q)


def _planner(q: str, t: str, today: pd.Timestamp, latest: bool) -> list[dict]:
    if s := _short(t): return [_p("Profit planner", _name(t), s, t)]
    s0, d0 = _start(t, latest); x = trade(q, today, d0); sc, k = _what_if(q); note = x["notes"]; sell = min(x["sell"], d0 + pd.DateOffset(years=2))
    if x["past"] is not None and not x["own"]:
        h = data.history(t).Close.loc[:min(x["past"], data.CUTOFF)]
        if len(h) and x["past"] <= data.CUTOFF: x["own"] = float(h.iloc[-1]); note.append(f"the buy price is the recorded close on {day(h.index[-1])}, {rs(x['own'])}")
        else: note.append(f"the price paid on {day(x['past'])} is not known, so the starting price is used")
    try: r = _run(t, sell, s0, d0, sc, k)
    except ValueError: return [_p("Profit planner", _name(t), f"There is no trading day between the buy and sell dates. The sell date must be after {day(d0)}.", t)]
    X, D = r["all"], r["dates"]; i, j = S.index_of(D, x["buy"]), len(D) - 1
    if i >= j: return [_p("Profit planner", _name(t), f"There is no trading day between {day(x['buy'])} and {day(sell)}, so a profit cannot be worked out.", t)]
    bp = x["own"] or (s0 if i == 0 else None); each = bp or float(np.median(X[:, i])); qty = x["qty"] or (int(x["cash"] // each) if x["cash"] else 100)
    if x["cash"]: note.append(f"{rs(x['cash'], 0)} buys {qty:,} whole shares at {rs(each)}")
    elif not x["qty"]: note.append("no number of shares was given, so 100, as on the page")
    if not 1 <= qty <= 10_000_000: return [_p("Profit planner", _name(t), f"One share costs about {rs(each)}, so that amount does not buy a whole share." if x["cash"] else "The number of shares must be between 1 and 10,000,000.", t)]
    c = x["costs"]; e = planner.evaluate(X, i, j, qty, c, bp); bs, bb = planner.best_sell(X, i, qty, c, bp), planner.best_buy(X, 0, j)
    tgt = x["target"] or (100 * (x["level"] / e["buy_price"] - 1) if x["level"] else 15.); hit, drop = planner.target_hit(X, i, j, abs(tgt), bp), planner.target_hit(X, i, j, -abs(tgt), bp); share = lambda v: (pc(100 * v / e["invested"]) if abs(v) >= .0005 * e["invested"] else "under 0.1%") + " of the money paid"
    bought = f"already bought at {rs(x['own'])} a share" if x["own"] else f"bought on {day(D[i])} at {'about ' if not bp else ''}{rs(e['buy_price'])} a share"
    text = f"""{qty:,} shares of {_name(t)}, {bought}, sold on {day(D[j])}.{' Assumed: ' + '; '.join(note) + '.' if note else ''}{f' What-if: includes the average past move after {E.label(*sc).lower()} at {100 * k:.0f}% strength.' if sc else ''}
Money paid for the shares: {rs(e['invested'], 0)}. Charges for buying and selling, about {rs(e['charges'])} in total with brokerage of {c.brokerage_pct:g}% and securities transaction tax of {c.stt_pct:g}% on each side, are already taken off below. Capital gains tax is not.
Typical result (the middle outcome): {result(e['median'])}, {share(e['median'])}.
Average across the middle 8 in 10 outcomes: {result(e['mean80'])}, {share(e['mean80'])}. This average is a separate figure, not the typical result.
Bad case (1 in 10 is worse): {result(e['p10'])}, {share(e['p10'])}.
Good case (1 in 10 is better): {result(e['p90'])}, {share(e['p90'])}.
Chance of any profit: {100 * e['p_profit']:.0f}%. Predicted sell price: {rs(e['sell_price'])}.
Break-even: the shares must sell above about {rs(_even(e['buy_price'], qty, c))} each to cover charges."""
    first = _p("Profit planner", f"{qty:,} {t[:-3]} shares sold on {day(D[j])}", text, t, d0)
    days = f"""For {_name(t)}, within {day(D[0])} to {day(D[j])}.
The models' day to sell: {day(D[bs['i']])}, with a typical result of {result(bs['median'])} on {qty:,} shares and a {100 * bs['p_profit']:.0f}% chance of any profit. {'This is simply the end of the window, because the models assume slow average growth, so waiting always looks slightly better. It is not a timing signal.' if bs['at_end'] else 'It comes from the added event and the growth estimate.' if sc else 'With no event added, small differences between days are mostly chance in the simulation, not a timing signal.'}
The models' day to buy: {day(D[bb['i']])}. {'No later day has a lower typical price than the first day.' if bb['i'] == 0 else f"Its typical price is {rs(bb['price'])}, {bb['saving_pct']:.1f}% below the first day, and waiting was cheaper in {100 * bb['p_cheaper']:.0f}% of simulations. Near 50% is no better than a coin toss."}
Selling at a target: the close reaches {rs(e['buy_price'] * (1 + abs(tgt) / 100))}, {abs(tgt):.4g}% above the buy price, at some point in {100 * hit['p']:.0f}% of simulations{f", typically around {day(D[hit['i']])}" if hit['i'] else ''}. It falls {abs(tgt):.4g}% below the buy price, to {rs(e['buy_price'] * (1 - abs(tgt) / 100))}, at some point in {100 * drop['p']:.0f}%."""
    cv = bs["curve"].set_index("i"); ends = [n for n in cv.index if n == j or D[n].month != D[n + 1].month]
    more = "By model, for the same trade:\n" + "\n".join(f"- {m}: typically {result(y['median'])}, from {result(y['p10'])} to {result(y['p90'])}, chance of profit {100 * y['p_profit']:.0f}%" for m, y in ((m, planner.evaluate(v, i, j, qty, c, bp)) for m, v in r["sims"].items()))
    more += "\nBy the day you sell:\n" + "\n".join(f"- {day(D[n])}: typically {result(cv['median'][n])}, from {result(cv.p10[n])} to {result(cv.p90[n])}, chance of profit {100 * cv.p_profit[n]:.0f}%" for n in ends)
    best = re.search(r"\b(?:best|better|right|good) (?:day|time|date)|\bwhen\b|target|stop[ -]?loss|\d ?%\s*(?:profit|gain|return|loss)", q, re.I); two = _p("Profit planner", f"better days and targets for {t[:-3]}", days, t, d0, 1. if best else .8)
    return [*([two, first] if best else [first, two]), _p("Profit planner", f"{t[:-3]} by model and by sell day", more, t, d0, .6)]


def _even(price: float, qty: int, c: planner.Costs) -> float:
    lo, hi = price * .9, price * 1.2 + 20 / qty * 5
    for _ in range(50):
        m = (lo + hi) / 2; lo, hi = (m, hi) if planner.net_profit(price, m, qty, c) < 0 else (lo, m)
    return hi


LONG = {21: "1 month", 63: "3 months", 126: "6 months", 252: "1 year"}


def _horizon(q: str, today, allowed=(21, 63, 126, 252)) -> int | None:
    D, L = _dates(q, today); e = [today + x for x in L] + [d for d in D if d > today]
    return min(allowed, key=lambda n: abs(n - (e[0] - today).days * 252 / 365)) if e else None


def _accuracy(q: str, today) -> list[dict]:
    a, b = S.accuracy(); a = a[a.model != "Previous average"]; load = lambda f: json.loads((data.DATA / f).read_text()); n = lambda v, k=0: "not applicable" if pd.isna(v) else f"{v:.{k}f}%"
    row = lambda r: f"- {r['model']}: typical error {n(r['Typical error %'], 1)}, right direction {n(r['Right direction %'])}, real price inside the 80% range {n(r['Inside 80% range %'])}, {r['Forecasts']:,} forecasts"
    hz = _horizon(q, today, (21, 63, 126)); part = lambda d: f"{LONG[d]} ahead, best first:\n" + "\n".join(row(r) for r in a[a.days == d].sort_values("Typical error %").to_dict("records"))
    out = [_p("Accuracy", "past dates, 2018 to 2026", "Half of forecasts missed by less than the typical error. Right direction near 50% is a coin toss. The ideal share inside the range is 80%. \"No change\" means simply assuming the price stays the same. The blend, Average of all, does not predict the price better than assuming no change.\n" + "\n".join(part(d) for d in ((hz,) if hz else (21, 63, 126))) + "\nTested at 12 past dates on 240 randomly chosen stocks still listed today.", None, data.CUTOFF)]
    h = data.table("holdout"); out.append(_p("Accuracy", "prices the models never saw, 30 October to 2 December 2026", "One month ahead, best first:\n" + "\n".join(row(r) for r in b.sort_values("Typical error %").to_dict("records")) + f"\n{100 * float((h.iloc[21] > h.iloc[0]).mean()):.0f}% of stocks rose in this month, which flatters models that expect growth. One month is a single test, not proof.", None, "2026-12-02", .9))
    if re.search(r"\bnew|garch|regime|hybrid|before|improv|blend|macro|added", q, re.I):
        z = load("blend_test.json"); u, g = z["unseen"], z["hybrid_macro"]["63"]
        out.append(_p("Accuracy", "did the newer models help", "GARCH, regime switching and the hybrid were added to the first five models. Tested on December 2024 to April 2026.\n" + "\n".join(f"- {l}: blend error {z[d]['Previous average']['error']:.1f}% before and {z[d]['Average of all']['error']:.1f}% now, against {z[d]['No change']['error']:.1f}% for no change. Inside the range {z[d]['Previous average']['inside']:.0f}% before and {z[d]['Average of all']['inside']:.0f}% now" for d, l in (("21", "1 month"), ("63", "3 months"), ("126", "6 months"))) + f"\nIn November 2026, which nobody tuned on, the error was {u['new']['error']:.1f}% with the new blend against {u['previous']['error']:.1f}% before. Adding macro features to the hybrid made its three-month error {g['with']:.1f}% against {g['without']:.1f}% without, so they are left out.", None, None, .7))
    if re.search(r"calibrat|cautious|resiz|range|wid|worst|quarter", q, re.I):
        c = load("calibration_test.json"); w = c["63"]["all_dates"]
        out.append(_p("Accuracy", "would cautious prices or resized ranges help", f"No, so the forecasts were left as they are. Tested on a date every quarter since 2015: settings chosen on {c['tune_dates']} dates, checked on {c['check_dates']} later ones.\n" + "\n".join(f"- {LONG[int(d)]}: range penalty {c[d]['now']['check']['range_loss']:.2f} now and {c[d]['ranges_by_stock']['check']['range_loss']:.2f} resized (lower is better); blend error {c[d]['all_dates']['error']:.1f}% against {c[d]['all_dates']['error_no_change']:.1f}% for no change; inside the range {c[d]['all_dates']['inside']:.0f}%" for d in ("21", "63", "126")) + f"\nFrom {day(w['worst_date'])}, only {w['worst_inside']:.0f}% of stocks stayed inside their three-month range.", None, None, .7))
    if re.search(r"trend|industr|sector|annual|account|result|fundamental", q, re.I):
        z = load("trend_test.json"); y = z["10 months->63"]; c = load("accounts_test.json")
        out.append(_p("Accuracy", "do industry trends or annual results help", f"Industry trends: not enough to use. The typical three-month error went from {y['error_no_change']:.2f}% to {y['error_with_trend']:.2f}%. In November 2026 the year's leading industries tended to lag (rank correlation {z['nov_2026']['year']:+.2f}).\nAnnual results: no, so they do not move predicted prices.\n" + "\n".join(f"- {l}: error {c[d]['error_without']:.2f}% without and {c[d]['error_with']:.2f}% with annual results; {c[d]['dates_better']} of {c[d]['tests']} dates improved" for d, l in (("63", "3 months"), ("126", "6 months"), ("252", "1 year"))), None, None, .7))
    return out[2:] + out[:2] if re.search(r"\bhelp|trend|annual|accounts|resiz|calibrat|newer|cautious", q, re.I) else out


def screen(q: str, today) -> dict:
    """What a question about all stocks asks for: measure, order, filters, model and length."""
    low = bool(re.search(r"\b(?:lowest|least|smallest|calm\w*|safe\w*|stable|minimum|cheapest)\b", q, re.I)); chance = re.search(r"chance|probab|odds|likely", q, re.I); fall = re.search(r"\b(?:fall|drop|decline|lose|losers?)\b", q, re.I)
    if re.search(r"volatil|risk|safe|calm|jumpy|stable|swing", q, re.I): key, up = "sigma", low
    elif re.search(r"bad case|downside|worst case", q, re.I): key, up = "down", not (low or re.search(r"\bbest\b", q, re.I))
    elif re.search(r"good case|upside|best case|potential", q, re.I): key, up = "up", low
    elif re.search(r"traded|turnover|liquid", q, re.I): key, up = "Turnover_cr", low
    elif chance: key, up = "p_up", low != bool(fall)
    else: key, up = "chg", low or bool(fall)
    m = re.search(rf"\b(above|over|more than|greater than|at least|below|under|less than)\s+{RS}{NUM}\s*(%|per ?cent|crore)?(?! ?(?:days?|weeks?|months?|years?))\b", q, re.I); flt = None
    if m: flt = ("s0" if not m[3] and re.search(r"₹|\brs|price|rupee|cost|stocks? (?:under|below|above|over)", q, re.I) else "Turnover_cr" if m[3] == "crore" else key, "below" if m[1].lower() in ("below", "under", "less than") else "above", _n(m[2]))
    n = re.search(r"\b(?:top|best|first|list|show|worst|lowest|highest)\s+(\d{1,2})\b|\b(\d{1,2})\s+(?:\w+ ){0,2}(?:stocks|shares|companies)\b", q, re.I)
    return {"key": key, "ascending": up, "filter": flt, "count": min(25, max(1, int(n[1] or n[2]))) if n else 10, "industry": next((k for k, rx in INDUSTRY.items() if re.search(rx, q) or k.lower() in q.lower()), None),
            "model": next((x for x in MODELS if re.search(rf"\b{x}\b", q, re.I)), "Average of all"), "days": _horizon(q, today) or 63}


SHOWN = {"sigma": "yearly volatility", "down": "bad case", "up": "good case", "Turnover_cr": "daily trading", "p_up": "chance of a rise", "chg": "predicted change", "s0": "price"}


def _stocks(q: str, tickers: list[str], today) -> list[dict]:
    x = screen(q, today); s = data.table("signals"); s = s[(s.days == x["days"]) & (s.model == x["model"])].set_index("Ticker").join(data.companies()[["Name", "Industry", "Turnover_cr"]])
    s = s.assign(chg=100 * (s["median"] / s.s0 - 1), down=100 * (s.p10 / s.s0 - 1), up=100 * (s.p90 / s.s0 - 1), p_up=100 * s.p_up, sigma=100 * s.sigma); every = s; s = s[s.Turnover_cr >= 1]
    line = lambda t, r: f"{t[:-3]} ({r.Name}{', ' + r.Industry if isinstance(r.Industry, str) else ''}): close on 30 October 2026 {rs(r.s0)}, predicted close {rs(r['median'])}, predicted change {pc(r.chg)}, chance of a rise {r.p_up:.0f}%, bad case {pc(r.down)}, good case {pc(r.up)}, yearly volatility {r.sigma:.0f}%, trades ₹{r.Turnover_cr:,.1f} crore a day"
    base = f"{LONG[x['days']]} ahead from the 30 October 2026 close, {x['model']}{' (all models blended)' if x['model'] == 'Average of all' else ' model'}. Stocks trading under ₹1 crore a day are left out."; warn = "\nThis is not a list of what to buy. Differences in predicted change are small next to the ranges, and in tests the models picked direction no better than chance."; out = []
    for t in tickers:
        if t in every.index: r = every.loc[t]; out.append(_p("All stocks", t[:-3], base + "\n" + line(t, r) + f".\nOut of {len(s):,} stocks, {int((s[x['key']] > r[x['key']]).sum()):,} have a higher {SHOWN[x['key']]}.", t, data.CUTOFF))
    where = ""
    if re.search(r"\b(?:which|what|best|by|each|every)\b.{0,20}\b(?:industry|industries|sectors?)\b", q, re.I) and not x["industry"]:
        g = s.dropna(subset=["Industry"]).groupby("Industry"); g = pd.DataFrame({"n": g.size(), **{k: g[k].median() for k in ("chg", "p_up", "down", "up", "sigma", "Turnover_cr", "s0")}}).sort_values(x["key"], ascending=x["ascending"])
        out.append(_p("All stocks", "by industry", base + f" The middle stock of each industry, ordered by {SHOWN[x['key']]} (Nifty 500 stocks only, as others have no industry recorded):\n" + "\n".join(f"{i}. {k}: predicted change {pc(r.chg)}, chance of a rise {r.p_up:.0f}%, bad case {pc(r.down)}, good case {pc(r.up)}, yearly volatility {r.sigma:.0f}%, {r.n:.0f} stocks" for i, (k, r) in enumerate(g.iterrows(), 1)) + warn, None, data.CUTOFF)); return out
    if tickers and not re.search(r"\b(?:which|top|list|other|than)\b", q, re.I): return out
    if x["industry"]: s = s[s.Industry == x["industry"]]; where = f" in {x['industry']} (Nifty 500 stocks only)"
    if f := x["filter"]: s = s[s[f[0]] > f[2]] if f[1] == "above" else s[s[f[0]] < f[2]]; where += f" with {SHOWN[f[0]]} {f[1]} {f[2]:g}"
    o = s.sort_values(x["key"], ascending=x["ascending"]).head(x["count"])
    text = base + f"\nNumber of stocks{where}: {len(s):,}." + (f" Of these, {int((s.p_up > 50).sum()):,} have a chance of a rise above 50%. The middle stock's predicted change is {pc(s.chg.median())} and its yearly volatility {s.sigma.median():.0f}%." if len(s) else "")
    if len(o): text += f"\nThe {len(o)} with the {'lowest' if x['ascending'] else 'highest'} {SHOWN[x['key']]}:\n" + "\n".join(f"{i}. {line(t, r)}" for i, (t, r) in enumerate(o.iterrows(), 1)) + warn
    return [*out, _p("All stocks", f"{'lowest' if x['ascending'] else 'highest'} {SHOWN[x['key']]}{where}", text, None, data.CUTOFF)]


def _diary(q: str, tickers: list[str], today) -> list[dict]:
    d = diary.entries(); due = diary.due(d); w = d[(d.status == "waiting") & ~d.index.isin(due.index)]; R = diary.results(d); mine = d[d.set == "mine"].sort_values("made", ascending=False); lock = d[d.set == "start"]
    text = f"Waiting for their date: {len(w):,} forecasts. Ready to score: {len(due):,}. Scored: {int((d.status == 'scored').sum()):,}." + (f" The next date is {day(w.target.min())}." if len(w) else "") + f"\nYour own saved forecasts: {len(mine):,}, on {mine.ticker.nunique()} stocks." + (f" Locked forecasts covering every stock: {len(lock):,} for {lock.ticker.nunique():,} stocks, locked on {day(lock.made.iloc[0])}, starting from the 30 October 2026 close." if len(lock) else "")
    text += ("\nResults so far:\n" + "\n".join(f"- {'Every stock' if r.set == 'start' else 'Your forecasts'}, {r.length}: {r.forecasts:,} scored on {r.dates} separate dates, typical error {r.error:.1f}% against {r.no_change:.1f}% for no change, real price in range {r.inside:.0f}%" for r in R.itertuples()) if len(R) else "\nNothing has been scored yet, so there is no result to report.") + ("\nForecasts that are ready are scored with the button on the Diary page." if len(due) else "")
    def rows(x): return "\n".join(f"- {r.ticker[:-3]} for {day(r.target)}: predicted {rs(r.mid)}, range {rs(r.low)} to {rs(r.high)}, chance of a rise {100 * r.p_up:.0f}%, from {rs(r.s0)} on {day(r.start)}, saved {day(r.made)}, " + ("waiting" if r.status == "waiting" else "no price was found" if r.status == "no price" else f"real price {rs(r.actual)}, {'in range' if r.low <= r.actual <= r.high else 'missed'}") for r in x.itertuples())
    out = [_p("Diary", "summary", text, None, today)]; m = mine[mine.ticker.isin(tickers)] if tickers else mine
    if len(m): out.append(_p("Diary", "your forecasts" + (f" on {', '.join(t[:-3] for t in tickers)}" if tickers else ""), f"{len(m)} saved, newest first{', the latest 20 shown' if len(m) > 20 else ''}:\n" + rows(m.head(20)), tickers[0] if tickers else None, today))
    elif tickers: out.append(_p("Diary", "your forecasts", f"You have no saved forecast on {', '.join(map(_name, tickers))}.", tickers[0], today))
    for t in tickers:
        if len(x := lock[lock.ticker == t].sort_values("target")): out.append(_p("Diary", f"locked forecasts for {t[:-3]}", rows(x), t, x.made.iloc[0], .9))
    return out


def _events(q: str, t: str, today) -> list[dict]:
    b = _bare(q, [t]); page = "Events and drivers"; out = []; f, ev = _factor(b), _event(b); year = re.search(r"\b(199\d|20[0-2]\d)\b", b)
    if s := _short(t): return [_p(page, _name(t), s, t)]
    if f:
        fx = E.factor_effect(t, {f[0]: f[1]})
        if fx is None: out.append(_p(page, f"{f[0]} and {t[:-3]}", "This stock has under 60 weeks of history, too little to measure its links to the economy.", t))
        else:
            x = fx.set_index("Factor").loc[f[0]]; u = " points" if f[0] == "US 10-year yield" else "%"
            out.append(_p(page, f"if {f[0]} moves {f[1]:+g}{u}", f"If {f[0]} moves {f[1]:+g}{u} and nothing else changes, the measured link implies about {pc(x['Effect on stock %'])} for {_name(t)}. Sensitivity: {x['Sensitivity']:+.2f}% for each {'1 point' if u != '%' else '1%'} rise. The link is {'statistically reliable' if x['Reliable'] else 'not statistically reliable, so it may be chance'}." + (" A higher USD/INR means a weaker rupee." if f[0] == "USD/INR" else ""), t, today))
    elif ECONOMY.search(b):
        try:
            old = files.has(t); m = live.factor_moves_to_cutoff() if old else live.factor_moves(); fx = E.factor_effect(t, dict(zip(m.Factor, m.Move)))
            if fx is None: out.append(_p(page, f"the economy and {t[:-3]}", "This stock has under 60 weeks of history, too little to measure its links to the economy.", t))
            else:
                now = m.set_index("Factor"); tot = fx.loc[fx.Reliable, "Effect on stock %"].sum()
                out.append(_p(page, f"what the economy implies for {t[:-3]}", f"Over the last five sessions{' to 30 October 2026' if old else ''}, moves with a statistically reliable link imply about {pc(tot)} for {_name(t)}.\n" + "\n".join(f"- {r['Factor']}: level {now.Now.get(r['Factor'], np.nan):,.2f}, moved {r['Factor move']:+.2f}{' points' if 'yield' in r['Factor'] else '%'}; the stock moves {r['Sensitivity']:+.2f}% for each {'1 point' if 'yield' in r['Factor'] else '1%'} rise; implied effect {r['Effect on stock %']:+.2f}%; {'reliable' if r['Reliable'] else 'not reliable'} link" for r in fx.to_dict("records")), t, data.CUTOFF if old else today))
        except Exception: out.append(_p(page, "the economy", "Live economy data could not be loaded just now.", t))
    def drift(c, d): i = E.expected_impact(t, c, d); return f"- {E.label(c, d)}: {pc(i['d1'])} after 1 day, {pc(i['d5'])} after 5 days, {pc(i['d21'])} after 21 days; {i['own_events']} of its own cases and {i['past_cases']} past case{'s' if i['past_cases'] != 1 else ''} across {i['compared_with']}"
    many = re.search(r"\b(?:each|every|all|which|kinds?|types?)\b.*\bevents?\b|\bdrift\b", b, re.I)
    if ev or many: out.append(_p(page, f"average move of {t[:-3]} after {'events' if many and not ev else E.label(*ev).lower()}", f"Average move of {_name(t)} beyond its normal drift. Its own cases are blended with its industry's. With one or two cases, treat it as an illustration.\n" + "\n".join(drift(*x) for x in ([ev] if ev else E.scenarios())), t, data.CUTOFF))
    if TREND.search(b) or WIDE.search(b) or re.search(r"\b2026\b", b):
        y = E.trend_2026(t)
        if y: out.append(_p(page, f"{t[:-3]} in 2026", f"{_name(t)}, {day(y['from'])} to 30 October 2026: {pc(y['year'])}, which is {y['vs_nifty']:+.1f} points against the Nifty 50. October alone: {pc(y['october'])}. Worst fall from a high: {y['worst_fall']:.1f}%." + (f" The middle stock in {y['industry']} moved {pc(y.get('industry_year'))}." if y.get("industry") else "") + (f"\nReason given in the 2026 trend report: {y['reason']}. " + {"Yes": "The price moved the way this suggests.", "No": "The price did not move the way this suggests, compared with the Nifty."}.get(y["agrees"], "It does not say which way the price should have moved.") if y["reason"] else ""), t, data.CUTOFF))
    if PAST.search(b) or ev or many or not out:
        I = E.impacts(); I = I[(I.Ticker == t) & (I.date <= data.CUTOFF)]; s = E.shocks(); s = s[(s.Ticker == t) & (s.Date <= data.CUTOFF)]; when = ""
        if year: I, s, when = I[I.date.dt.year == int(year[1])], s[s.Date.dt.year == int(year[1])], f" in {year[1]}"
        if ev: I = I[(I.category == ev[0]) & (I.direction == ev[1])]
        n = len(I); I = I.reindex(I.d5.abs().sort_values(ascending=False).index).head(12).sort_values("date", ascending=False)
        out.append(_p(page, f"past events for {t[:-3]}{when}", (f"{n} known event{'s' if n != 1 else ''}{when}{', the 12 largest shown' if n > 12 else ''}. The moves are the measured moves of {_name(t)}:\n" + "\n".join(f"- {day(x.date)}, {x.title} ({x.category}): {x.what_happened.rstrip(".")}. Stock {pc(x.d1)} in 1 day, {pc(x.d5)} in 5 days, {pc(x.d21)} in 21 days" for x in I.itertuples())) if n else f"No known events are recorded for {_name(t)}{when}.", t, data.CUTOFF, .9))
        if not ev:
            if re.search(r"\b(?:fall|drop|crash|decline)", b, re.I): s = s[s.move < 0]; when = " down" + when
            elif re.search(r"\b(?:rise|jump|gain|spike)", b, re.I): s = s[s.move > 0]; when = " up" + when
            n = len(s); s = s.reindex(s.move.abs().sort_values(ascending=False).index).head(10)
            out.append(_p(page, f"sudden one-day moves of {t[:-3]}{when}", (f"{n} one-day move{'s' if n != 1 else ''}{when} that the market does not explain, largest first. Some early ones may be data errors:\n" + "\n".join(f"- {day(x.Date)}: {pc(x.move)}, Nifty {pc(x.nifty)}, {x.volume_x:.1f} times normal volume, {pc(x.after_21d)} against the market over the next 21 days. {'Around: ' + x.near_event if isinstance(x.near_event, str) else 'Dividend or split that day' if x.corp_action else 'Cause not recorded'}" for x in s.itertuples())) if n else f"No sudden one-day moves were found for {_name(t)}{when}.", t, data.CUTOFF, .9))
        if files.has(t) and len(e := files.events(t)) and not ev: out.append(_p(page, "dated events from the supplied files", "\n".join(f"- {day(x.date)}: {x.title}. {x.what_happened}" for x in e.sort_values("date", ascending=False).itertuples()), t, data.CUTOFF, .7))
    return out


def find(q: str, pages: list[str], tickers: list[str], selected: str | None, today: pd.Timestamp, latest: bool = True) -> list[dict]:
    """The passages for a question, from the pages it is about."""
    own = tickers or ([selected] if selected else []); out = []
    if "accuracy" in pages: out += _accuracy(q, today)
    if "stocks" in pages: out += _stocks(q, tickers, today)
    if "diary" in pages: out += _diary(q, tickers, today)
    for t in own:
        if "planner" in pages: x = _planner(q, t, today, latest); out += x if len(own) == 1 else x[:2]
        if "forecast" in pages: out += _forecast(q, t, today, latest)
        if "events" in pages: out += _events(q, t, today)
        elif WIDE.search(q) and t in S.modelled().index: out += _events("in 2026", t, today)[:1]
    if "topic" in pages and re.search(r"\b(?:bad|good) case\b", q, re.I): out.append(_p("Assistant", "what the bad case and good case mean", "The models simulate thousands of possible prices. The bad case is the level that 1 in 10 simulated outcomes falls below. The good case is the level that 1 in 10 goes above. The other 8 in 10 land between them, which is the likely range. Neither is the worst or best that can happen.", None))
    elif "topic" in pages and (a := K.answer(q, own[0] if own and own[0] in S.modelled().index else None)): out.insert(0 if pages == ["topic"] else len(out), _p("Assistant", "how the app works", a, own[0] if own else None))
    return out
