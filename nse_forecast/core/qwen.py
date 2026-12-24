"""Answers from a Qwen 3.5 model running on this computer through Ollama. Uses the same data tools as Claude mode."""
from __future__ import annotations
import json, re, time, urllib.error, urllib.request
import pandas as pd
from core import assistant as A, company, files, knowledge as K, rag, record

BASE = "http://127.0.0.1:11434"      # this computer only
ROUNDS = 8
THINK_LIMIT = 300
LIMIT = 150      # seconds for a whole answer, after which the app gives a basic one
OPTIONS = {"num_ctx": 16384, "temperature": 0.2, "num_predict": 700, "presence_penalty": 0}      # the default penalty discourages repeating figures exactly
EXTRA = """

Rules for using the tools:
- Every price, date, percentage or count about a stock or the models must be copied exactly from a tool result in this conversation. Never estimate one or recall one from memory.
- Call the tool you need straight away, without announcing it. Use dates as YYYY-MM-DD.
- For a past day use daily_record; to compare stocks or sum up a period, daily_record with end_date for each stock; for a list of days, daily_prices; for a company's whole past, company_history; for the future, forecast.
- When asked why a price moved, call problem_history or daily_record and give only causes listed there under events. If none is listed, say "the cause is not recorded". Never suggest possible causes such as market sentiment, earnings or sector trends.
- "Did better" or "beat" means a larger percentage change over the whole period, never a higher share price. For a year, call daily_record once per stock with date YYYY-01-01 and end_date YYYY-12-31, and compare change_pct before you say yes or no.
- Compare risk by yearly_volatility_pct from find_stock: higher means riskier. Never judge risk by counting events or shocks. If prices_since is recent, say the history is short.
- If a question about the future gives no date, forecast three months from today, never today or tomorrow.
- When asked whether to buy or sell, say you cannot advise, then give the three-month range and chance of a rise from forecast.
- You are Qwen 3.5, an AI model running on the user's computer through Ollama. If asked which AI model answers questions, say that, and that the price forecasts come from the app's eight forecast models instead.
- For today's or the latest price, call daily_record with today's date: it has closing prices up to today, although the forecast models learned only up to 30 October 2026.
- The app has no data on treasury bills, bonds, deposits, mutual funds or crypto. Say so, and do not answer about the selected stock instead.
- If a tool returns an error, fix the input and try once more, or tell the user what is missing.
- For a company's sales, profit, debt, valuation, people, owners or business, use company_files with its symbol; to rank companies by such figures, compare_companies; to find which companies make or do something, search_companies. Copy amounts with their unit (₹ crore or US$ million) and never convert them. These accounts do not say why a figure changed, so never give a reason.
- For HDFC Bank, answer only from company_files, daily_record and the other tools. It has nothing after 30 October 2026, not even a price for today: say so if asked. FY27 runs from April 2026 to March 2027.
- Answer the question in the first sentence, then add only what matters. Stay under 120 words unless asked for detail. Do not list every model unless asked, and do not offer further options at the end."""


class QwenError(Exception):
    """Qwen could not answer; the message is fit to show to the user."""


def models() -> list[str]:
    """Qwen 3.5 versions installed in Ollama, or an empty list if Ollama is not running."""
    try:
        with urllib.request.urlopen(BASE + "/api/tags", timeout=1.5) as r:
            m = json.load(r).get("models", [])
    except (OSError, ValueError):
        return []
    size = {x["name"]: x.get("size", 0) for x in m if x.get("name", "").startswith("qwen3.5:") and "cloud" not in x["name"]}
    return sorted(size, key=size.get, reverse=True)


def _chat(model: str, msgs: list, tools: list, on_text, until: float, think: bool = False) -> dict:
    body = {"model": model, "messages": msgs, "tools": tools, "stream": True, "think": think, "keep_alive": "15m", "options": OPTIONS | ({"num_predict": 3000} if think else {})}      # reasoning counts towards the length
    req = urllib.request.Request(BASE + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    text, thought, calls, done = "", "", [], None
    try:
        with urllib.request.urlopen(req, timeout=max(5, until - time.monotonic())) as r:
            for line in r:
                if time.monotonic() > until:
                    raise QwenError("Qwen took too long")
                if not line.strip():
                    continue
                x = json.loads(line)
                if x.get("error"):
                    raise QwenError(f"Qwen stopped with an error ({str(x['error'])[:160]})")
                m = x.get("message", {}); calls += m.get("tool_calls") or []; thought += m.get("thinking") or ""
                if m.get("content"):
                    text += m["content"]
                    if "<" not in text[:12]: on_text(text)
                if x.get("done"):
                    done = x.get("done_reason") or "stop"
    except urllib.error.HTTPError as e:
        raise QwenError(f"Ollama returned an error ({e.read()[:160].decode('utf-8', 'replace')})") from e
    except (OSError, ValueError) as e:
        raise QwenError("Qwen could not be reached or took too long") from e
    if done is None:
        raise QwenError("Qwen stopped before finishing its answer")
    return {"text": re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip(), "calls": calls, "done": done, "thought": thought}


def exact(question: str, today: pd.Timestamp, last: str | None) -> tuple[str, str] | None:
    """Plain look-ups of recorded prices need no model: the recorded table is instant and cannot be misquoted."""
    q = question.lower()
    if re.search(A.OTHER, q):
        a, t = A.offline(question, today, last)
        return (a, t or last) if a == A.NOT_COVERED else None
    if re.search(r"\bwhy\b|explain|compare|versus|\bvs\b|better|worse|should|\bmeans?\b|reason|because|\bthan\b|\bor\b|\bwhich\b|\bmost\b|\bleast\b|how (many|far|long|often)|\btimes\b|\bif\b|would|"
                 r"average|total|below|above|beat|chance|risk|\bnifty\b", q):
        return None      # needs reasoning, not just a look-up
    hit = A._about(question, last); about = hit[0] if hit else last
    if files.has(about) and files.asks(question) and not re.search(r"score ?-?(sheet|card)|daily (record|price)|full history", q):
        return None      # the answer is in the supplied documents, not the price record
    years = set(re.findall(r"\b(?:19|20)\d\d\b", q)); d = record.dates(question, today, past=True)
    span = re.search(r"\b(from|between)\b.*\b(to|and|until|till)\b", q)
    if (len(years) > 1 or len(d) > 1) and not span or len(years) > 2 or len(d) > 2:
        return None
    if re.search(r"\band\b", q) and not span and len(A._named(question, everyone=True)) > 1 and re.search(r"\band\b\s+(?!(high|low|close|open|volume)\b)", q):
        return None
    a, t = A.offline(question, today, last)
    return (a, t) if record.MARK in a or a.startswith("I could not fetch today") else None


def _call(run: dict, name: str, args: dict) -> str:
    """Long price lists would push the question out of a small model's memory, so it gets a summary of the period instead."""
    if name == "daily_prices" and {"symbol", "start_date", "end_date"} <= set(args):
        a, b = pd.Timestamp(args["start_date"]), pd.Timestamp(args["end_date"])
        if (b - a).days > 45:
            r = json.loads(run["daily_record"].call({"symbol": args["symbol"], "date": args["start_date"], "end_date": args["end_date"]}))
            return json.dumps(r | {"about": "Summary of the whole period, because it is too long to list day by day. The app has a button to download every day."}, ensure_ascii=False)
    return run[name].call(args)


def _unfounded(answer: str, seen: str) -> list[str]:
    """Figures in the answer that are not in the passages or tool results, allowing for rounding."""
    have = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", seen) if x.strip(",")]; out = []
    for x in re.findall(r"\d[\d,]*(?:\.\d+)?", re.sub(r"qwen ?3\.5|\bQ\d|\bFY ?\d+|\bCET-?1|\bAT-?1|\bTier 1", "", answer, flags=re.I)):
        x = x.rstrip(","); k = len(x.split(".")[1]) if "." in x else 0; v = float(x.replace(",", ""))
        if (v > 31 or k) and not any(abs(h - v) <= .5 * 10 ** -k + 1e-9 if v < 1e4 or k else abs(h - v) <= .5 + 1e-9 for h in have): out.append(x)
    return out


def _unsupported(answer: str, seen: str) -> bool:
    """True if the answer states rupee amounts, percentages or decimals that appear nowhere in the conversation."""
    have = {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", seen) if x.strip(",")}
    said = re.findall(r"₹\s*(\d[\d,]*(?:\.\d+)?)|(?:Rs\.?|INR)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*%|\b(\d[\d,]*\.\d+)\b", re.sub(r"qwen ?3\.5", "", answer, flags=re.I))
    return any(float(next(y for y in x if y).replace(",", "")) not in have for x in said if next((y for y in x if y), "").strip(","))


def known(question: str, today: pd.Timestamp, last: str | None) -> tuple[str, dict, dict] | None:
    """For "why did it move" questions, the recorded facts, looked up here so that finding the cause is not left to the model."""
    if not re.search(r"\bwhy\b|\breason|\bcaus|what (happened|went wrong)", question, re.I):
        return None
    d = [x for x in record.dates(question, today, past=True) if x[0] <= today]; y = re.search(r"\b((?:19|20)\d\d)\b", question)
    hit = A._about(question, last); t = hit[0] if hit else last
    if files.has(t) and not (d or y) and re.search(r"fall|fell|drop|declin|down|\bup\b|rise|rose|risen|move|crash|low|weak|under ?perform", question, re.I):
        d = []; y = re.match(r"(2026)", "2026")      # its records end in October 2026, so "why has it fallen" means that year
    if not t or not (d or y) or (y and not d and int(y[1]) > today.year):
        return None
    try:
        if d and d[0][1] == "day":
            args = {"symbol": t, "date": str(d[0][0].date())}
        else:
            a = d[0][0] if d else pd.Timestamp(int(y[1]), 1, 1); b = a + (pd.offsets.MonthEnd(0) if d else pd.offsets.YearEnd(0))
            args = {"symbol": t, "date": str(a.date()), "end_date": str(b.date())}
        r = A.daily_record(**args)
    except ValueError:
        return None
    own = [e for e in r["events"]]
    r["how_to_answer"] = ("State the size and direction of the move, then the listed events with their dates. Say the move came around the time of the event; do not say it is proven to be the cause."
                          if own else "No event is recorded. Say the cause is not recorded, and do not suggest one.")
    return "daily_record", args, r


def _also(q: str, t: str) -> str:
    """Says so when the user used a company's old or short name, so that the model does not take it for another company."""
    w = [x for x in re.findall(r"[A-Za-z0-9&]+", q) if A.S.ALIAS.get(x.lower()) == t and x.lower() not in A.data.companies().Name[t].lower()]
    return f", the same company as {w[0]}: use the name {w[0]} in the answer" if w else ""


def ask(model: str, history: list[dict], today: str, on_step=lambda name, args: None, on_text=lambda text: None, think: bool = False) -> str:
    """history: [{role, content}] of plain text, ending with the user's question."""
    old = [{"role": m["role"], "content": m["content"][:1500]} for m in history[-7:-1]]
    while old and old[0]["role"] != "user":
        old.pop(0)
    msgs = [{"role": "system", "content": A.SYSTEM + EXTRA}, *old, {"role": "user", "content": f"(Today is {today}.)\n{history[-1]['content']}"}]
    q = history[-1]["content"].split("\n(Stock selected")[0]; sel = re.search(r"\(Stock selected in the app: .*, (\S+\.NS)\)", history[-1]["content"])
    if sel and A._about(q, sel[1]) and sel[1] not in A._several(q, sel[1]):      # the question names its own company, so the one selected in the app only misleads
        msgs[-1]["content"] = msgs[-1]["content"].split("\n(Stock selected in the app")[0]
    named = A._about(q, sel[1] if sel else None) or next((h for m in reversed(old) if m["role"] == "user" and (h := A._named(m["content"].split("\n(Stock selected")[0], everyone=True))), None) or ([sel[1]] if sel else [])
    part = files.direct(q, named[0] if named else None)
    if k := None if part else known(q, pd.Timestamp(today), sel[1] if sel else None):
        on_step(k[0], k[1]); msgs[-1]["content"] += "\n\nRecorded facts, already looked up. Answer from these:\n" + json.dumps(k[2], ensure_ascii=False)
    r = company.rank_question(q); own = bool(re.search(r"\bdiary\b", q, re.I)) and not r; mk = rag.companies(q) if not (part or own or r) and rag.market(q) and not A.K.MODEL_WORDS.search(q) else None; doc = not own and not r and not mk and files.has(named[0] if named else None) and not files.APP.search(q)
    if part:
        on_step("company_files", {"symbol": named[0]}); looked_up = True
        msgs[-1]["content"] += "\n\nText from a report the user added, already looked up. Answer from this only, name the report and page, and copy figures exactly, without adding ₹ or any unit the text does not give:\n" + json.dumps(company.lookup(named[0], q), ensure_ascii=False)
    elif own:      # the diary is easily confused with the older backtests
        on_step("model_facts", {}); looked_up = True
        msgs[-1]["content"] += "\n\nThe forecast diary, already looked up. Answer from this only. Past backtests and November 2026 scores are not diary results, so leave them out:\n" + K.diary_answer(None)
    elif doc:
        msgs[-1]["content"] += "\n\n" + files.STOP
        if files.relevant(q):      # the best passages are found here, so that the search is not left to a small model
            on_step("company_files", {}); msgs[-1]["content"] += "\n\nPassages from the supplied HDFC Bank files, already looked up. Answer from these and name the source and date. If they do not answer the question, say the files do not cover it. Copy figures exactly and do not calculate new ones:\n" + json.dumps(files.lookup(q), ensure_ascii=False); looked_up = True
        else: looked_up = False
        others = [] if re.search(r"target|report|broker|estimate|rating|direct|analyst", q, re.I) or not company.asks(q) else [t for t in A._several(q, sel[1] if sel else None) if t != files.TICKER]
        if others:
            msgs[-1]["content"] += "\n\nTo compare the companies, use these yearly figures, which are on the same basis, and not the bank's quarterly filing:\n" + json.dumps({"HDFC Bank": company.yearly(files.TICKER, 3)} | {t: company.lookup(t, q, 2) for t in others} | {"in_order": company.side_by_side([files.TICKER, *others])}, ensure_ascii=False); looked_up = True
            for t in others: on_step("company_files", {"symbol": t})
        if re.search(r"forecast|predict|\bworth\b|\bwill\b|\bcould\b|\bbuy\b|\bsell\b|invest|future|next|\bin \d+ (day|week|month|year)", q, re.I) and not re.search(r"\d+ *(shares|units|qty)", q, re.I) and not [d for d in record.dates(q, pd.Timestamp(today), past=True) if d[0] <= A.data.CUTOFF and re.search(r"\b20\d\d", q)]:
            args = {"symbol": files.TICKER, "date": str(A._date(q, pd.Timestamp(today)).date())}
            try:
                f = A.forecast(**args); f["models"] = {"Average of all": f["models"]["Average of all"]}; on_step("forecast", args); looked_up = True
                msgs[-1]["content"] += "\n\nForecast by this app's models, already worked out. If the question is about the future price or about buying or selling, give this range and chance of a rise. Never say whether to buy or sell:\n" + json.dumps(f, ensure_ascii=False)
            except ValueError:
                pass
    elif r:
        on_step("compare_companies", {}); msgs[-1]["content"] += "\n\nRanking from company accounts, already worked out. Answer from it, in this order, and copy figures exactly:\n" + json.dumps(r, ensure_ascii=False); looked_up = True
    elif mk:
        on_step("search_companies", {}); looked_up = True
        msgs[-1]["content"] += "\n\nCompanies found by searching what every company does, already looked up. Answer from these: name the ones that really do what was asked, leave out any that only use or supply it. Say that companies_found companies matched and that these are the closest, not the full list. Do not recommend any:\n" + json.dumps(mk, ensure_ascii=False)
    elif named and named[0] in files.GROUP and files.has(files.TICKER) and not files.APP.search(q) and re.search(r"profit|income|revenue|result|doing|perform|stake|premium|\baum\b|quarter|business", q, re.I):
        on_step("company_files", {}); msgs[-1]["content"] += "\n\nPassages from HDFC Bank's files about this company, a subsidiary that is also listed on the NSE, so say nothing about it being unlisted. Answer from these, and look up prices only if asked. Name the source and date, and copy figures exactly:\n" + json.dumps(files.lookup(q), ensure_ascii=False); looked_up = True
        if company.asks(q): msgs[-1]["content"] += "\n\nThe company's own accounts:\n" + json.dumps(company.lookup(named[0], q), ensure_ascii=False)
    elif named and (company.asks(q) or files.covers(q, named[0])):
        looked_up = True; some = A._several(q, sel[1] if sel else None) or named[:1]
        for t in some:
            on_step("company_files", {"symbol": t}); msgs[-1]["content"] += f"\n\nFacts about {A.data.companies().Name[t]} ({t}){_also(q, t)}:\n" + json.dumps(company.lookup(t, q, 4 if len(some) == 1 else 2, len(some) > 1), ensure_ascii=False)
        if len(some) > 1: msgs[-1]["content"] += "\n\nThe companies in order on each measure. Use this to say which is higher:\n" + "\n".join(company.side_by_side(some))
        msgs[-1]["content"] += "\n\nAnswer from these facts. Copy figures and units exactly, say which quarter or year they are for, and name the source (company accounts on Yahoo Finance, or the added report with its date). If they do not answer the question, say the app does not have it. Do not give reasons that are not stated."
    elif named and not k and not files.APP.search(q) and not A.K.MODEL_WORDS.search(q) and not files.PRICE.search(q) and (x := rag.search(q, named[0], 5)):
        on_step("company_files", {"symbol": named[0]}); looked_up = True
        msgs[-1]["content"] += f"\n\nThe best matching records about {A.data.companies().Name[named[0]]} ({named[0]}), already looked up. Answer from these if they cover the question, copy figures exactly and name the source. If they do not, use a tool:\n" + json.dumps(rag.shown(x), ensure_ascii=False)
    else: looked_up = False
    run = {t.name: t for t in A._wrap()}
    tools = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}} for t in run.values()]
    seen = " ".join(m["content"] for m in msgs[1:]); looked = bool(k) or looked_up
    retried, until = False, time.monotonic() + (THINK_LIMIT if think else LIMIT)
    for i in range(ROUNDS):
        r = _chat(model, msgs, tools if i < ROUNDS - 1 else [], on_text if looked else lambda text: None, until, think)      # nothing is shown until figures can be backed by data
        if not r["calls"]:
            if re.search(r"<tool_call|<function=|</tool_call", r["text"]) or not r["text"]:      # a tool call written as text, or nothing at all
                if retried:
                    raise QwenError("Qwen did not give a usable answer")
                retried = True
                msgs.append({"role": "user", "content": "Your last reply was not usable. Call the tool properly, or answer in plain English."})
                continue
            if not looked and _unsupported(r["text"], seen):      # figures that came from nowhere
                if retried:
                    raise QwenError("Qwen gave figures without looking them up")
                retried = True
                msgs += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": "You gave figures without looking them up, so they cannot be trusted. Call the right tool now, then answer from its result."}]
                continue
            if (doc or looked_up) and (bad := _unfounded(r["text"], seen)):
                if retried:
                    raise QwenError("Qwen gave figures that are not in the files")
                retried = True
                msgs += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": f"These figures are not in the data you were given: {', '.join(bad[:6])}. Write the answer again without them, copying figures exactly, or look them up with a tool."}]
                continue
            return r["text"] + ("\n\n(The answer was cut off at the length limit.)" if r["done"] == "length" else "")
        msgs.append({"role": "assistant", "content": r["text"], "tool_calls": r["calls"][:6]} | ({"thinking": r["thought"]} if r["thought"] else {}))
        for c in r["calls"][:6]:
            f = c.get("function", {}); name, args = f.get("name", ""), f.get("arguments") or {}
            if name not in run:
                out = json.dumps({"error": f"There is no tool called {name}. Use one of: {', '.join(run)}."})
            else:
                on_step(name, args); looked = looked or name != "find_stock"      # finding a symbol gives no prices
                try:
                    out = _call(run, name, args)
                except Exception as e:      # wrong or missing inputs: let the model correct them
                    out = json.dumps({"error": str(e)[:300]})
            if len(out) > 6000:
                out = out[:6000] + " ...(shortened; ask for a shorter period)"
            seen += " " + out
            msgs.append({"role": "tool", "tool_name": name, "content": out})
    raise QwenError("Qwen needed too many steps")
