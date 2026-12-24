import uuid
import pandas as pd
import streamlit as st
import ui
from functools import partial
from core import assistant as A, data, qwen, record


@st.cache_resource
def default_client():
    return A.make_client()


@st.cache_data(ttl=10, show_spinner=False)
def qwen_models():
    return qwen.models()


msgs = st.session_state.setdefault("messages", [])
t = st.session_state.stock
nm = data.companies().Name[t]

with st.container(horizontal=True, vertical_alignment="center"):
    badge = st.empty()
    with st.popover("Connection"):
        engine = st.segmented_control("Who answers", ["Qwen 3.5", "Claude", "Basic"], default="Qwen 3.5", required=True, key="engine", persist_state="session")
        local, model, client, think = [], None, None, False
        if engine == "Qwen 3.5":
            local = qwen_models()
            if local:
                model = st.selectbox("Version", local, key="qwen_model", help="Larger versions answer better but more slowly.")
                think = st.toggle("Think longer", key="qwen_think", persist_state="session", help="Better for comparisons and calculations. In tests, answers took about a minute instead of 13 seconds, and sometimes over 3 minutes.")
                st.caption("Runs on this computer and is free. The first answer takes longer while the model loads.")
            else:
                st.write("Qwen runs on this computer through a free program called Ollama. Install Ollama from ollama.com, then run this in a terminal and reload the page:")
                st.code("ollama pull qwen3.5:9b", language="powershell")
        elif engine == "Claude":
            st.write("Claude can reason over several stocks and events and explain them. API use is billed to your Claude Console account.")
            st.text_input("Claude API key", type="password", key="api_key", persist_state="session", help="Kept in memory for this browser session only. You can instead set ANTHROPIC_API_KEY before starting the app.")
            client = A.make_client(st.session_state.api_key) if st.session_state.get("api_key") else default_client()
        else:
            st.write("Answers come from keyword rules and this app's data, without an AI model.")
    if model or client:
        badge.badge(f"{'Qwen 3.5' if model else 'Claude'} is {'thinking longer' if think else 'answering'}, using this app's data", icon=":material/check:", color="green")
    else:
        badge.badge({"Qwen 3.5": "Qwen is not running, so answers use basic mode", "Claude": "No Claude access yet, so answers use basic mode"}.get(engine, "Basic mode: answers by keyword from this app's data"), icon=":material/info:", color="orange")
    if msgs and st.button("Clear chat", icon=":material/delete:", type="tertiary"):
        msgs.clear(); st.rerun()

for m in msgs:
    with st.chat_message(m["role"]):
        if m.get("steps"):
            with st.expander("What I checked", type="compact"):
                for s in m["steps"]: st.markdown(f"- {s}")
        st.markdown(m["content"].replace("$", "\\$"))
        if m.get("by"):
            st.caption(f"Written by {m['by']}. Check important figures against the other pages.")
        if s := m.get("download"):
            st.download_button(f"Download every day for {s[:-3]}", partial(record.csv, s), f"{s[:-3]}_daily_to_2026-10-30.csv", "text/csv", key=f"dl_{m['id']}", icon=":material/download:", on_click="ignore")

prompt = st.chat_input("Ask about a stock or how the models work", submit_mode="disable")
if not msgs:
    short = t[:-3]
    sug = {f"What could {short} be worth in 6 months?": f"What could {short} be worth in 6 months?", f"What problems hit {short} in the past?": f"What problems hit {short} in the past?",
           f"Show the full history of {short}": f"Show the full history of {short}", "How do the models work?": "How do the models work?", "How accurate are you?": "How accurate are your forecasts?"}
    slot = st.empty()
    pick = slot.pills("Try asking", list(sug), key="sug")
    prompt = prompt or (sug[pick] if pick else None)
    if prompt: slot.empty()

if prompt:
    msgs.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt.replace("$", "\\$"))
    with st.chat_message("assistant"):
        steps, calls, note, used, by = [], [], "", None, None
        today = pd.Timestamp(ui.today())
        status, live = st.status(":shimmer[Working on it]", type="compact"), st.empty()      # `live` shows the answer as it is written
        with status:
            ans = None
            hist = [{"role": m["role"], "content": m["content"]} for m in msgs]
            hist[-1]["content"] += f"\n(Stock selected in the app: {nm}, {t})"

            def step(name, args):
                s = A.STEP.get(name, name) + (f" ({args['symbol']})" if isinstance(args, dict) and args.get("symbol") else "")
                calls.append((name, args)); steps.append(s); status.markdown(f"- {s}")
            if model:
                found = qwen.exact(prompt, today, st.session_state.get("chat_stock", t))
                if found:
                    ans, used = found; st.session_state.chat_stock = used
                else:
                    try:
                        ans = qwen.ask(model, hist, str(today.date()), step, lambda x: live.markdown(x.replace("$", "\\$")), **({"think": True} if think else {}))
                        by = f"Qwen 3.5 ({model.split(':')[1]}{', thinking longer' if think else ''})"
                    except qwen.QwenError as e:
                        note = f"{e}, so this is a basic answer."; steps.clear(); calls.clear()
            elif client:
                import anthropic
                try:
                    ans = A.ask(client, hist, str(today.date()), step)
                except anthropic.AuthenticationError:
                    note = "The Claude API key was not accepted, so this is a basic answer."
                except anthropic.RateLimitError:
                    note = "Claude is rate limited just now, so this is a basic answer."
                except anthropic.APIStatusError as e:
                    note = f"Claude returned an error ({e.message[:160]}), so this is a basic answer."
                except anthropic.APIConnectionError:
                    note = "Claude could not be reached, so this is a basic answer."
            if ans is None:
                ans, used = A.offline(prompt, today, st.session_state.get("chat_stock", t))
                if used: st.session_state.chat_stock = used
                if note: ans = f"*{note}*\n\n{ans}"
            status.update(label="Done", state="complete")
        live.markdown(ans.replace("$", "\\$"))
    msgs.append({"id": uuid.uuid4().hex, "role": "assistant", "content": ans, "steps": steps, "by": by, "download": A.download_ticker(ans, used, calls)})
    st.rerun()
