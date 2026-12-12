"""Zen AI's app (Streamlit). Everything it shows comes from the API (api.py), so start that first:
"Start Zen AI.bat" does both. Run alone:  python -m streamlit run app.py
"""
import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

import ui

API = os.environ.get("ZEN_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Zen AI", page_icon="🏦", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def line_chart(data, column, title, rule, rule_label, top):
    """One line over time in seal green, with the warning line in serial red."""
    base = alt.Chart(data).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", labelColor=ui.MUTED,
                                                                                  grid=False, domainColor=ui.RULE)))
    line = base.mark_line(color=ui.SEAL, strokeWidth=2, point=alt.OverlayMarkDef(color=ui.SEAL, size=28)).encode(
        y=alt.Y(f"{column}:Q", title=None, scale=alt.Scale(domain=[0, top]),
                axis=alt.Axis(labelColor=ui.MUTED, gridColor=ui.RULE, gridDash=[2, 3], domain=False, tickCount=5)),
        tooltip=[alt.Tooltip("quarter:N", title="Quarter"), alt.Tooltip(f"{column}:Q", title=title)])
    warn = alt.Chart(pd.DataFrame({"y": [rule]})).mark_rule(color=ui.SERIAL, strokeDash=[4, 3]).encode(y="y:Q")
    label = alt.Chart(pd.DataFrame({"y": [rule], "t": [rule_label]})).mark_text(
        color=ui.SERIAL, align="left", dx=4, dy=-7, fontSize=11).encode(y="y:Q", text="t:N", x=alt.value(0))
    return (line + warn + label).properties(height=230, width="container", title=alt.TitleParams(title, anchor="start", color=ui.INK,
                                                                              fontSize=14, fontWeight=600)).configure_view(
        stroke=None).configure(background="transparent", font="Public Sans")


def call(method, path, **kwargs):
    try:
        reply = requests.request(method, API + path, timeout=120, **kwargs)
    except requests.ConnectionError:
        st.error("Can't reach Zen AI's API. Start it with \"Start Zen AI.bat\" (it takes about 20 seconds to load).")
        st.stop()
    if reply.status_code >= 400:
        detail = reply.json().get("detail", reply.text) if "json" in reply.headers.get("content-type", "") else reply.text
        raise RuntimeError(detail if isinstance(detail, str) else str(detail))
    return reply.json()


@st.cache_resource(show_spinner=False)
def start_api_here():
    """On Streamlit Community Cloud there's only one program, so the API runs inside the app, in the background.
    Switched on by the ZEN_START_API=1 setting (in the app's secrets there); locally "Start Zen AI.bat" runs it."""
    import threading

    import uvicorn

    from api import app as api_app
    server = uvicorn.Server(uvicorn.Config(api_app, host="127.0.0.1", port=8000, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    return server


def wait_for_api():
    if os.environ.get("ZEN_START_API") == "1":
        start_api_here()
    for _ in range(120):
        try:
            if requests.get(API + "/health", timeout=3).json().get("status") == "ok":
                return
        except (requests.ConnectionError, requests.Timeout, ValueError):
            pass
        time.sleep(1)
    st.error("Zen AI's API didn't start. Check its window for errors.")
    st.stop()


@st.cache_data(ttl=600, show_spinner=False)
def cached(path, **params):
    return call("GET", path, params=params)


with st.spinner("Loading Zen AI (about 20 seconds the first time)..."):
    wait_for_api()
overview = cached("/overview")

html(ui.masthead(overview["latest_quarter"]))
html(ui.lede(overview))

look_up, watch, assistant_tab, reports, monitoring, about = st.tabs(
    ["Look up a bank", "Watch list", "Assistant", "Ask the reports", "Monitoring", "How it works"])

# ----- look up a bank -----
with look_up:
    left, right, example = st.columns([3, 1.3, 1.6], vertical_alignment="bottom")
    name = left.text_input("Bank name", key="bank_name", placeholder="Part of the name, e.g. First Republic")
    state = right.text_input("State", key="bank_state", placeholder="Any state")
    example.button("See SVB in December 2022", width="stretch", on_click=st.session_state.update,
                   kwargs={"bank_name": "Silicon Valley Bank", "bank_state": "", "example_quarter": "December 2022"})
    if not name or len(name) < 2:
        st.caption("Type at least two letters of a bank's name. Every bank that has filed a report since 2018 is here, "
                   "including the ones that failed.")
    else:
        matches = cached("/banks", name=name, state=state)["matches"]
        if not matches:
            st.info("No bank name contains that. Try fewer words, or leave the state empty.")
        else:
            labels = [f"{m['name'].title() if m['name'].isupper() else m['name']}, {m['state'].title()}, {m['assets']}{', failed ' + m['failed_on'] if m['failed_on'] else ''}"
                      for m in matches]
            a, b = st.columns([3, 1.3])
            pick = matches[labels.index(a.selectbox("Bank", labels))]
            history = cached(f"/banks/{pick['cert']}/history", quarters=20)["quarters"]
            options = [q["quarter"] for q in reversed(history)]
            wanted = st.session_state.pop("example_quarter", None)
            quarter = b.selectbox("Report", options, index=options.index(wanted) if wanted in options else 0)
            risk = cached(f"/banks/{pick['cert']}/risk", quarter=quarter)

            html(ui.bank_header(risk))
            a, b = st.columns(2, gap="medium")
            with a:
                html(ui.classic_panel(risk["classic_failure_risk"]))
            with b:
                html(ui.bank_run_panel(risk["bank_run_risk"]))

            st.write("")
            chart = pd.DataFrame(history).assign(date=lambda d: pd.to_datetime(d["date"]))
            x, y = st.columns(2, gap="medium")
            x.altair_chart(line_chart(chart, "classic_riskier_than_pct", "Classic risk: riskier than % of banks",
                                      95, "riskiest 5%", 100), theme=None)
            y.altair_chart(line_chart(chart, "bank_run_points", "Bank-run points", 5, "high", 8), theme=None)

            with st.expander("Every warning sign next to the typical bank"):
                signs = risk["warning_signs_vs_typical_bank"]
                st.dataframe(pd.DataFrame([{"Warning sign": v["meaning"].capitalize(), "This bank": v["this_bank"],
                                            "Typical bank": v["typical_bank"]} for v in signs.values()]),
                             hide_index=True, width="stretch")
            with st.expander("Past failures whose last report looked most like this one"):
                similar = cached(f"/banks/{pick['cert']}/similar-failures", quarter=quarter)
                st.dataframe(pd.DataFrame([{"Bank": s["name"], "State": s["state"], "Failed on": s["failed_on"],
                                            "Size": s["assets"], "Similarity": s["similarity"]}
                                           for s in similar["most_similar_past_failures"]]), hide_index=True,
                             width="stretch", column_config={"Similarity": st.column_config.ProgressColumn(
                                 "Similarity", min_value=0.0, max_value=1.0, format="%.2f")})
                st.caption("Similar numbers in the last report before failing, not the same causes. 1.00 would be identical.")
            st.caption(risk["note"] + " FDIC insurance covers up to $250,000 per depositor, per bank, per ownership category.")

# ----- watch list -----
with watch:
    a, b, c = st.columns([1.6, 1, 1], vertical_alignment="bottom")
    by = a.segmented_control("Rank by", ["classic", "bank_run"], default="classic",
                             format_func=lambda v: "Classic failure risk" if v == "classic" else "Bank-run risk") or "classic"
    where = b.text_input("State", key="watch_state", placeholder="Any state")
    size = c.number_input("At least this big, $ billion", min_value=0.0, value=0.0, step=1.0)
    listing = cached("/watch-list", by=by, state=where, limit=25, min_assets_billion=size)
    if not listing["banks"]:
        st.info("No bank matches. Check the state's spelling or lower the size.")
    else:
        st.dataframe(pd.DataFrame([{"Bank": r["name"], "State": r["state"], "Size": r["assets"],
                                    "Classic risk": r["classic_riskier_than_pct"],
                                    "Bank-run risk": f"{r['bank_run_level']}, {r['bank_run_points']} of 8"}
                                   for r in listing["banks"]]), hide_index=True, width="stretch", height=560,
                     column_config={"Classic risk": st.column_config.ProgressColumn(
                         "Classic risk (riskier than % of banks)", min_value=0, max_value=100, format="%.1f%%")})
    st.caption(f"{listing['quarter']} reports, {listing['banks_considered']:,} banks still open. {listing['note']}")

# ----- assistant -----
with assistant_tab:
    st.caption("Ask about any US bank's risk, the watch list, or why SVB, Signature, First Republic and Republic First "
               "failed. It looks the numbers up and quotes the regulators' reports; it never predicts a failure.")
    st.session_state.setdefault("chat", [])
    st.session_state.setdefault("session_id", None)
    for turn in st.session_state["chat"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["text"])
            if turn.get("tools"):
                with st.expander("What it looked up"):
                    for t in turn["tools"]:
                        st.code(f"{t['name']}({t['args']})", language=None)
                    for s in turn.get("sources", []):
                        st.markdown(f"- [{s['title']}, page {s['page']}]({s['url']})")
    if st.session_state["chat"] and st.button("New conversation"):
        st.session_state.update(chat=[], session_id=None)
        st.rerun()
    message = st.chat_input("How risky did SVB look at the end of 2022?")
    if message:
        st.session_state["chat"].append({"role": "user", "text": message})
        with st.spinner("Thinking..."):
            try:
                reply = call("POST", "/chat", json={"message": message, "session_id": st.session_state["session_id"]})
                st.session_state["session_id"] = reply["session_id"]
                st.session_state["chat"].append({"role": "assistant", "text": reply["answer"] + f"\n\n:gray[Answered in {reply['seconds']:.0f} seconds]",
                                                 "tools": reply["tools"], "sources": reply["sources"]})
            except RuntimeError as problem:
                st.session_state["chat"].append({"role": "assistant", "text": f"No answer this time. {problem}"})
        st.rerun()

# ----- ask the reports -----
with reports:
    st.caption("Answers come only from nine official documents, with the page each fact came from. If they don't "
               "cover a question, it says so instead of guessing.")
    with st.expander("The nine documents"):
        for d in cached("/documents"):
            st.markdown(f"- [{d['title']}]({d['url']})")
    question = st.text_input("Question", placeholder="What was the root cause of Signature Bank's failure?")
    if question:
        with st.spinner("Searching the reports..."):
            try:
                result = call("POST", "/documents/ask", json={"question": question})
                with st.container(key="zen_answer"):
                    st.markdown(result["answer"])
                for s in result["sources"]:
                    st.markdown(f"[{s['n']}] [{s['title']}, page {s['page']}]({s['url']})")
                st.caption(f"Answered in {result['seconds_total']:.0f} seconds by {result['model']}")
            except RuntimeError as problem:
                st.error(str(problem))

# ----- monitoring -----
with monitoring:
    st.caption("How the service is doing: every API request and every Gemini call is logged.")
    hours = st.select_slider("Period", options=[1, 24, 24 * 7, 24 * 30], value=24,
                             format_func=lambda h: {1: "Last hour", 24: "Last day", 168: "Last week", 720: "Last month"}[h])
    if st.button("Refresh"):
        st.rerun()
    m = call("GET", "/monitoring", params={"hours": hours})
    a, b, c, d = st.columns(4)
    speed = m["answer_speed"]
    a.metric("API requests", m["requests"])
    a.caption(f"{m['request_errors']} errors")
    b.metric("AI answers", m["answers"])
    b.caption(f"{m['answer_failures']} failed")
    c.metric("Typical answer time", f"{speed['typical']:.1f}s" if speed["typical"] is not None else "none yet")
    c.caption(f"slowest 5%: {speed['slowest_5_percent']:.1f}s" if speed["slowest_5_percent"] is not None else "")
    d.metric("Gemini requests that worked", f"{m['gemini_ok_percent']:.0f}%" if m["gemini_ok_percent"] is not None else "none yet")
    d.caption(f"{m['tokens']['in'] + m['tokens']['out']:,} tokens used")
    left, right = st.columns(2)
    with left:
        st.markdown("**Gemini models**")
        if m["gemini_models"]:
            st.dataframe(pd.DataFrame([{"Model": k, "Requests": v["requests"], "OK": v["ok"], "Typical s": v["typical"],
                                        "Slowest 5% s": v["slowest_5_percent"], "Tokens in": v["tokens_in"],
                                        "Tokens out": v["tokens_out"]} for k, v in m["gemini_models"].items()]),
                         hide_index=True, width="stretch")
        st.markdown("**Tools the assistant used**")
        if m["tools_used"]:
            st.bar_chart(pd.Series(m["tools_used"], name="times"), color=ui.SEAL, horizontal=True)
    with right:
        st.markdown("**Endpoints**")
        if m["endpoints"]:
            st.dataframe(pd.DataFrame([{"Endpoint": k, "Requests": v["requests"], "Errors": v["errors"],
                                        "Typical s": v["typical"], "Slowest 5% s": v["slowest_5_percent"]}
                                       for k, v in m["endpoints"].items()]), hide_index=True, width="stretch")
        st.markdown("**Latest problems**")
        if m["latest_problems"]:
            st.dataframe(pd.DataFrame(m["latest_problems"]), hide_index=True, width="stretch")
        else:
            st.caption("None.")

# ----- how it works -----
with about:
    html("""<div class="zen-prose">
<h3>Two scores, because 2023 showed one isn't enough</h3>
<p>Every US bank files its numbers with the FDIC each quarter. Zen AI reads all of them since 2000, about 755,000
reports from 11,800 banks, and turns each into 30 warning signs: capital, profit, loans going bad, construction
lending, brokered and uninsured deposits, losses hidden in bonds, growth.</p>
<p><b>Classic failure risk</b> comes from a model trained only on 2000 to 2012, then tested on 2015 to 2024, years it
never saw. It put 26 of the 33 banks that failed in those years among the riskiest 1% in their last report. It missed
SVB, Signature and First Republic, because it learned from failures caused by bad loans and thin capital, and they had
neither.</p>
<p><b>Bank-run risk</b> is a points check for what sank them instead: uninsured deposits, hidden bond losses, too little
cash, deposits leaving. It was designed after 2023, so flagging SVB proves little. On the fair tests it caught Republic
First in 2024, and banks it rated high before 2023 failed three times as often as the rest.</p>
<h3>Answers with sources</h3>
<p>The assistant looks numbers up with seven tools instead of remembering them, and searches nine official documents
by keywords and by meaning, then re-ranks what it finds. Every fact comes with its page; if the documents don't cover
a question, it says so.</p>
<h3>What it is not</h3>
<p>These are screening scores from public reports that arrive about two months after each quarter, not predictions
that any bank will fail, and not advice on where to keep money. FDIC insurance covers up to $250,000 per depositor,
per bank, per ownership category.</p>
</div>""")
