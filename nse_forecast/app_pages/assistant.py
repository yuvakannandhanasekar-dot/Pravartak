import datetime as dt, json, logging, threading, uuid
import pandas as pd
import streamlit as st
import ui
from functools import partial
from core import agent, assistant as A, data, files, machine, qalog, qwen, record, suggest, trace, vectors, web


@st.cache_resource
def default_client():
    return A.make_client()


@st.cache_data(ttl=10, show_spinner=False)
def qwen_models():
    return qwen.models()


@st.cache_resource
def warm():
    """Opens the vector database in the background, because the first time takes several seconds."""
    threading.Thread(target=vectors.warm, daemon=True).start()


warm()
msgs = st.session_state.setdefault("messages", [])
t = st.session_state.stock
nm = data.companies().Name[t]

with st.container(horizontal=True, vertical_alignment="center"):
    badge = st.empty()
    with st.popover("Connection"):
        engine = st.segmented_control("Who answers", ["Stock agent", "Claude", "App data"], default="Stock agent", required=True, key="engine", persist_state="session")
        usual = [x for x in ("My files", "Web", "App pages") if x != "Web" or web.ON]; local, model, client, think, reads = [], None, None, False, usual
        if engine == "Stock agent":
            st.write("Qwen answers only from the sources selected here: files you added on the Company files page, and this app's Forecast, Profit planner, Accuracy, All stocks, Diary, and Events and drivers pages.")
            reads = st.pills("It may read", ["My files", "Web", "App pages"], default=usual, selection_mode="multi", key="agent_sources", persist_state="session", help=("" if web.ON else "Web is off unless you select it. ") + "With Web on, the company's name and the main words of your question are sent to Google News. The company's symbol is sent to Yahoo Finance.")
            if vectors.opened() and (n := vectors.counts()):
                st.caption(f"Vector database: {n[0]:,} passages from your files and {n[1]:,} web items, kept on this computer.")
                if n[1] and st.button("Clear stored web items", icon=":material/delete:", type="tertiary", help="Your files stay. News that is still online is stored again when you ask about it."):
                    vectors.clear_web(); st.rerun()
            local = qwen_models()
            if local:
                model = st.selectbox("Version", local, key="qwen_model", help="Larger versions answer better but more slowly.")
                think = st.toggle("Think longer", key="qwen_think", persist_state="session", help="Better for comparisons and calculations. In tests, answers took about a minute instead of 13 seconds, and sometimes over 3 minutes.")
                st.caption("Runs on this computer and is free. The first answer takes longer while the model loads.")
            else:
                st.write("Qwen runs on this computer through a free program called Ollama. Install Ollama from ollama.com, then run this in a terminal and reload the page:")
                st.code("ollama pull qwen3.5:9b", language="powershell")
        elif engine == "Claude":
            st.write("Claude uses all of this app's data and can reason over several stocks and events. API use is billed to your Claude Console account.")
            st.text_input("Claude API key", type="password", key="api_key", persist_state="session", help="Kept in memory for this browser session only. You can instead set ANTHROPIC_API_KEY before starting the app.")
            client = A.make_client(st.session_state.api_key) if st.session_state.get("api_key") else default_client()
        else:
            st.write("Answers come from keyword rules and this app's own data, including its forecasts, without an AI model.")
    if engine == "Stock agent":
        only = [{"My files": "your files", "Web": "stock news and data", "App pages": "this app's pages"}[x] for x in reads]; only = " and ".join([", ".join(only[:-1]), only[-1]] if len(only) > 1 else only)
        badge.badge(f"Qwen 3.5 {'is thinking longer, with' if think else 'uses only'} {only}" if model and reads else "Choose a source under Connection" if model else "Qwen is not running, so you see the passages only", icon=":material/check:" if model and reads else ":material/info:", color="green" if model and reads else "orange")
    elif client: badge.badge("Claude is answering, using this app's data", icon=":material/check:", color="green")
    else: badge.badge({"Claude": "No Claude access yet, so answers use this app's data"}.get(engine, "Answers by keyword from this app's data"), icon=":material/info:", color="orange")
    with st.popover("Question log", icon=":material/table_view:"):
        st.write("Every question and answer is saved to a CSV file on this computer, one detail per row: the work done, times, sources with their full text, memory, hardware and software. It opens in Excel.")
        if n := qalog.size():
            st.caption(f"Saved in data/log/assistant_log.csv ({n / 1e6:,.1f} MB). Clearing the chat does not remove it.")
            st.download_button("Download the whole log", qalog.download, "assistant_log.csv", "text/csv", key="log_all", icon=":material/download:", on_click="ignore")
            st.download_button(f"Download answers about {t[:-3]}", partial(qalog.download, t[:-3]), f"assistant_log_{t[:-3]}.csv", "text/csv", key="log_one", icon=":material/download:", on_click="ignore")
        else: st.caption("Nothing is saved yet. Ask a question to start it.")
    if msgs and st.button("Clear chat", icon=":material/delete:", type="tertiary"):
        msgs.clear(); st.rerun()

def sources(r, key, show):
    """Where an answer came from, one row per passage, with a file to download."""
    S, d = r["sources"], r["details"]
    if S:
        used = sum(x["used_in_answer"] for x in S)
        with st.expander(f"Sources and details ({used} used, {len(S)} read)" if used else f"Sources and details ({len(S)} passages)", expanded=show, icon=":material/link:"):
            st.dataframe(pd.DataFrame([{"No.": x["number"], "Used": x["used_in_answer"], "From": x["type"], "Title": x["title"], "Publisher": x["publisher"], "Published": x["published"], "Page": x["page"], "Found by": x.get("found_by"), "Relevance": x["relevance"], "Read at": x["read_at"], "Link": x["url"], "Chunk": x["chunk"]["id"], "Characters": x["chunk"]["characters"], "Chunk text": x["chunk"]["text"]} for x in S]), hide_index=True, key=f"src_{key}",
                         column_config={"Link": st.column_config.LinkColumn(display_text="Open"), "Used": st.column_config.CheckboxColumn(help="Cited in the answer"), "Relevance": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f", help="How closely the passage fits the question, by words or by meaning, from 0 to 1. It is not a measure of truth."), "Chunk": st.column_config.TextColumn(help="The id of the passage that was read"), "Chunk text": st.column_config.TextColumn(width="large", help="The whole passage. Double-click to read all of it.")})
            st.caption((f"Worked out with: {', '.join(d['app_pages_used'])}. " if d.get("app_pages_used") else "") + f"Asked on {d['asked_on']}, took {d['seconds']} seconds. Searched {d['files_searched']} of your files" + (f" and read {d['web_items_read']} web items." if "stock information from the web" in d["allowed_data"] else ". The web was not used.") + (f" Nothing after {pd.Timestamp(d['nothing_after']):%d %B %Y} was used for this stock." if d["nothing_after"] else "") + (f" Could not read: {', '.join(d['sources_unavailable'])}." if d["sources_unavailable"] else ""))
            st.download_button("Download details", json.dumps(r, ensure_ascii=False, indent=2), "answer_details.json", "application/json", key=f"meta_{key}", icon=":material/download:", on_click="ignore")


def logged(L, key):
    """How an answer was made: the main facts in a line, and every row that was saved to the log."""
    v = {}
    for r in L["rows"]: v.setdefault((r["section"], r["item"]), r)
    say = lambda s, i, text: text.format(x["value"], x["unit"]) if (x := v.get((s, i))) else None
    st.caption(" · ".join(x for x in (say("Summary", "Time taken", "{} {}"), say("Summary", "RAG pipeline used", "RAG pipeline: {}"), say("Summary", "Passages cited in the answer", "{} passages cited"), say("Language model", "Tokens written in all replies", "{} tokens written"),
                                      say("Memory", "App memory after", "app memory {} {}"), say("Memory", "Graphics memory in use, highest seen", "graphics memory {} {}"), say("Hardware", "Graphics card for the AI models", "{}") or say("Hardware", "Processor", "{}")) if x))
    one, many = f"answer_{L['rows'][0]['stock'].replace(', ', '_') or 'general'}_{L['rows'][0]['answer_id']}.csv", "assistant_log.csv"
    with st.container(horizontal=True):
        st.download_button("Download this answer (CSV)", partial(qalog.to_csv, L["rows"]), one, "text/csv", key=f"one_{key}", icon=":material/download:", type="primary", on_click="ignore", help=f"{one}: {len(L['rows'])} rows with the question, the answer and everything recorded about it.")
        st.download_button("All answers (CSV)", qalog.download, many, "text/csv", key=f"all_{key}", icon=":material/download:", on_click="ignore", help=f"{many}: every question asked so far.")
    with st.expander(f"Full record ({len(L['rows'])} rows)", icon=":material/table_view:"):
        if not L["saved"]: st.warning("These rows are not in the log file yet, because another program such as Excel has it open. Close it there. They are added with your next question.")
        names = list(dict.fromkeys(r["section"] for r in L["rows"])); pick = st.selectbox("Section", ["Everything", *names], index=1, key=f"sec_{key}")
        st.dataframe(pd.DataFrame([{"Section": r["section"], "No.": r["number"], "Detail": r["item"], "Value": r["value"], "Unit": r["unit"]} for r in L["rows"] if pick in ("Everything", r["section"])]), hide_index=True, key=f"log_{key}", column_config={"Section": st.column_config.Column() if pick == "Everything" else None, "Value": st.column_config.TextColumn(width="large", help="Double-click to read all of it."), "No.": st.column_config.TextColumn(width="small")})


for m in msgs:
    with st.chat_message(m["role"]):
        if m.get("steps"):
            with st.expander("What I checked", type="compact"):
                for s in m["steps"]: st.markdown(f"- {s}")
        st.markdown(m["content"].replace("$", "\\$"))
        if m.get("by"):
            st.caption(f"Written by {m['by']}. Check important figures against {'the sources' if m.get('agent') else 'the other pages'}.")
        if m.get("agent"): sources(m["agent"], m["id"], m is msgs[-1])
        if m.get("log"): logged(m["log"], m["id"])
        if s := m.get("download"):
            st.download_button(f"Download every day for {s[:-3]}", partial(record.csv, s), f"{s[:-3]}_daily_to_2026-10-30.csv", "text/csv", key=f"dl_{m['id']}", icon=":material/download:", on_click="ignore")

prompt = st.chat_input("Ask about a stock, a forecast or a trade" if engine == "Stock agent" else "Ask about a stock or how the models work", submit_mode="disable")
if not msgs:
    short = t[:-3]
    sug = {f"What could {short} be worth in 6 months?": f"What could {short} be worth in 6 months?", f"What problems hit {short} in the past?": f"What problems hit {short} in the past?",
           f"Show the full history of {short}": f"Show the full history of {short}", "How do the models work?": "How do the models work?", "How accurate are you?": "How accurate are your forecasts?"}
    if engine == "Stock agent":
        sug = {x: x for x in (f"What could {short} be worth in 6 months?", f"If I buy 100 shares of {short} and sell in 3 months, what is my profit?", f"What is the latest news on {short}?", f"What problems hit {short} in the past?", "Which stocks have the highest chance of a rise?", "How accurate are the forecasts?", "What does my diary say?") if ("Web" if "news" in x else "App pages") in reads}
        if "My files" in reads and files.passages(t): sug = {x.format(s=short): x.format(s=short) for x in (suggest.SUMMARY, suggest.RISKS)} | sug
    slot = st.empty()
    pick = slot.pills("Try asking", list(sug), key="sug")
    prompt = prompt or (sug[pick] if pick else None)
    if prompt: slot.empty()
elif msgs[-1]["role"] == "assistant":
    asked, about = [m["content"] for m in msgs if m["role"] == "user"], msgs[-1].get("about") or t
    if more := suggest.after(asked[-1], about[:-3], asked, reads if engine == "Stock agent" else None, bool(files.passages(about))):
        slot = st.empty()
        prompt = prompt or slot.pills("You could ask next", more, key=f"next_{msgs[-1]['id']}")
        if prompt: slot.empty()

if prompt:
    msgs.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt.replace("$", "\\$"))
    with st.chat_message("assistant"):
        steps, calls, note, used, by, got, before, asked_at, log = [], [], "", None, None, None, [], pd.Timestamp.now().tz_localize(dt.datetime.now().astimezone().tzinfo), None; wrote = None
        today = pd.Timestamp(ui.today())
        status, live = st.status(":shimmer[Working on it]", type="compact"), st.empty()
        with status, machine.Watch() as watch, trace.recording() as work:
            ans = None
            hist = [{"role": m["role"], "content": m["content"]} for m in msgs]
            hist[-1]["content"] += f"\n(Stock selected in the app: {nm}, {t})"

            def step(name, args):
                s = A.STEP.get(name, name) + (f" ({args['symbol']})" if isinstance(args, dict) and args.get("symbol") else "")
                calls.append((name, args)); steps.append(s); status.markdown(f"- {s}")
            if engine == "Stock agent":
                before = [m["content"] for m in msgs[:-1] if m["role"] == "user"][-3:]
                got = agent.ask(model, prompt, t, before, today, lambda x: (steps.append(x), status.markdown(f"- {x}")), "My files" in reads, "Web" in reads, think, "App pages" in reads, st.session_state.get("anchor", "Latest price") == "Latest price")
                ans = got["answer"]
                if got["details"]["written_by"]: by = f"Qwen 3.5 ({model.split(':')[1]}{', thinking longer' if think else ''})"
            elif client:
                import anthropic
                before = [m["content"] for m in msgs[:-1] if m["role"] == "user"][-10:]
                try:
                    with trace.step("Claude answered, using the app's tools"): ans = A.ask(client, hist, str(today.date()), step)
                    wrote = A.MODEL
                except anthropic.AuthenticationError:
                    note = "The Claude API key was not accepted, so this is a basic answer."
                except anthropic.RateLimitError:
                    note = "Claude is rate limited just now, so this is a basic answer."
                except anthropic.APIStatusError as e:
                    note = f"Claude returned an error ({e.message[:160]}), so this is a basic answer."
                except anthropic.APIConnectionError:
                    note = "Claude could not be reached, so this is a basic answer."
            if ans is None:
                with trace.step("Matched the question to the app's own data by rules"): ans, used = A.offline(prompt, today, st.session_state.get("chat_stock", t))
                if used: st.session_state.chat_stock = used
                if note: ans = f"*{note}*\n\n{ans}"
            status.update(label="Done", state="complete")
        try:
            R = qalog.rows(prompt, ans, asked_at, work, watch, engine="Claude" if wrote else engine if got else "App data", got=got, model=model if got else wrote, think=think, steps=steps, calls=calls, stock=used, selected=t, before=before, start="30 Oct 2026" if files.has(t) else st.session_state.get("anchor", "Latest price"))
            log = {"rows": R, "saved": qalog.save(R)}
        except Exception:      # the answer is worth more than its record
            logging.getLogger(__name__).exception("The answer could not be added to the question log"); st.toast("This answer could not be saved to the question log.", icon=":material/error:")
        live.markdown(ans.replace("$", "\\$"))
    msgs.append({"id": uuid.uuid4().hex, "role": "assistant", "content": ans, "steps": steps, "by": by, "agent": got, "log": log, "about": f"{got['details']['companies'][0]['symbol']}.NS" if got and got["details"]["companies"] else used, "download": None if got else A.download_ticker(ans, used, calls)})
    st.rerun()
