"""
Pagewise: ask questions about your documents, get answers with the page they came from.

Run locally:
    pip install -r requirements.txt
    export LLM_API_KEY="your-key"        # e.g. a free Groq key
    streamlit run app.py

Deploy free on Streamlit Community Cloud. Add these under App settings -> Secrets:
    LLM_API_KEY  = "your-key"
    LLM_BASE_URL = "https://api.groq.com/openai/v1"
    LLM_MODEL    = "openai/gpt-oss-120b"
    APP_PASSWORD = "optional access code"   # leave out to make the app open to everyone
"""

import hmac
import html
import os
import re

import streamlit as st

st.set_page_config(page_title="Pagewise", page_icon="📄", layout="centered",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------
# Look and feel: a dark, editor-style interface on a dotted canvas
# --------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&display=swap');

:root {
  --bg: #0A0A0A;
  --panel: #111111;
  --raised: #161616;
  --line: #2A2A2A;
  --line-soft: #1E1E1E;
  --text: #EDEDED;
  --muted: #8A8A8A;
  --white: #FAFAFA;
}

.stApp {
  background-color: var(--bg);
  background-image: radial-gradient(#1D1D1D 1px, transparent 1px);
  background-size: 22px 22px;
}
.stApp, .stMarkdown, .stButton button, label, input, textarea {
  font-family: 'Geist', system-ui, -apple-system, 'Segoe UI', sans-serif;
  color: var(--text);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 1.6rem; padding-bottom: 7rem; }

/* Top bar */
.topbar { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.4rem; }
.topbar .name { font-weight: 600; font-size: 1rem; letter-spacing: -0.01em; color: var(--white); }

/* Hero */
.hero { text-align: center; padding: 3.4rem 0 1.8rem; }
.hero-title {
  font-size: clamp(2.3rem, 6vw, 3.5rem); font-weight: 500; letter-spacing: -0.035em;
  line-height: 1.05; color: var(--white); margin: 0 0 1rem;
}
.hero-sub { color: var(--muted); font-size: 1.05rem; max-width: 30rem; margin: 0 auto; line-height: 1.55; }

/* Frame label, like the names above frames on a design canvas */
.frame-label { color: var(--muted); font-size: 0.82rem; margin: 1.6rem 0 0.6rem; }

/* Chat */
[data-testid^="stChatMessageAvatar"] { display: none; }
[data-testid="stChatMessage"] { background: transparent; padding: 0.35rem 0; gap: 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--raised); border: 1px solid var(--line); border-radius: 12px;
  padding: 0.8rem 1rem; margin: 1.2rem 0 0.4rem;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { line-height: 1.7; }

/* Page citations: monochrome tag with an inverted page number */
.cite {
  display: inline-flex; align-items: stretch; border-radius: 6px; overflow: hidden;
  font-size: 0.75rem; font-weight: 500; line-height: 1; vertical-align: 0.1em;
  margin: 0 0.15rem; border: 1px solid #343434; background: #171717;
}
.cite .f { padding: 0.3rem 0.5rem; color: var(--text); }
.cite .p { padding: 0.3rem 0.5rem; background: var(--white); color: #0A0A0A; font-weight: 600; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #0D0D0D; border-right: 1px solid var(--line-soft); }
section[data-testid="stSidebar"] .stApp, section[data-testid="stSidebar"] { background-image: none; }
.side-title { font-weight: 600; font-size: 0.95rem; margin: 0.2rem 0 0.8rem; color: var(--white); }
.side-label { color: var(--muted); font-size: 0.8rem; margin: 1rem 0 0.5rem; }
.doc {
  display: flex; gap: 0.65rem; align-items: center; padding: 0.55rem 0.65rem;
  border: 1px solid var(--line-soft); border-radius: 10px; margin-bottom: 0.4rem; background: var(--panel);
}
.doc .ext {
  font-size: 0.7rem; font-weight: 600; border: 1px solid #3A3A3A; color: var(--white);
  border-radius: 5px; padding: 0.15rem 0.35rem;
}
.doc .info { min-width: 0; }
.doc .name { font-size: 0.88rem; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text); }
.doc .meta { font-size: 0.76rem; color: var(--muted); }
.side-note { color: var(--muted); font-size: 0.88rem; }

[data-testid="stFileUploaderDropzone"] { background: var(--panel); border: 1px dashed #333; border-radius: 10px; }

/* Empty state */
.empty {
  border: 1px dashed #333; border-radius: 14px; padding: 1.5rem; text-align: center;
  background: rgba(17, 17, 17, 0.8);
}
.empty .t { font-size: 1.1rem; font-weight: 500; color: var(--white); margin-bottom: 0.35rem; }
.empty p { color: var(--muted); margin: 0; line-height: 1.55; }

/* Controls */
.stButton > button {
  border-radius: 8px; border: 1px solid var(--line); background: var(--raised); color: var(--text);
  font-weight: 500; transition: border-color 0.15s;
}
.stButton > button:hover { border-color: #5A5A5A; background: var(--raised); color: var(--white); }
.stButton > button:focus-visible { outline: 2px solid var(--white); outline-offset: 2px; }
[data-testid="stChatInput"] { border-radius: 12px; border: 1px solid var(--line); background: var(--panel); }
[data-testid="stChatInput"]:focus-within { border-color: #6A6A6A; }

/* Force dark colors on Streamlit's own widgets */
:root { color-scheme: dark; }
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
  background: var(--bg) !important;
}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea {
  background: var(--panel) !important; color: var(--text) !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; }
[data-testid="stChatInputSubmitButton"] { color: var(--white) !important; background: transparent !important; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * { color: var(--text) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] *, [data-testid="stFileUploaderDropzone"] small {
  color: var(--muted) !important;
}
[data-testid="stSpinner"] * { color: var(--muted) !important; }
section[data-testid="stSidebar"] * { color: var(--text); }
section[data-testid="stSidebar"] .doc .meta, section[data-testid="stSidebar"] .side-label,
section[data-testid="stSidebar"] .side-note { color: var(--muted); }
.stButton > button p { color: inherit !important; }

[data-testid="stFileUploaderDropzone"] button { background: #EDEDED !important; border: none !important; }
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * {
  color: #0A0A0A !important;
}
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 10px; background: var(--panel); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--muted) !important; }
.src p { color: var(--muted); font-size: 0.88rem; line-height: 1.55; margin: 0.45rem 0 1.1rem; }

[data-baseweb="select"] > div { background: var(--panel) !important; border-color: var(--line) !important; }
[data-baseweb="select"] * { color: var(--text) !important; }
[data-baseweb="popover"] * { background-color: var(--panel); color: var(--text); }

.step { display: flex; gap: 0.6rem; align-items: baseline; color: var(--muted); font-size: 0.88rem; margin: 0.3rem 0; }
.step .n { border: 1px solid #3A3A3A; border-radius: 5px; padding: 0 0.38rem; font-size: 0.72rem; color: var(--white); }

.step .sec { margin-left: auto; font-size: 0.78rem; }
.plan-title { color: var(--white); font-size: 0.85rem; font-weight: 600; margin: 0.2rem 0 0.4rem; }
.plan-item { color: var(--text); font-size: 0.9rem; margin: 0.2rem 0; }
.verdict { font-size: 0.9rem; margin: 0.1rem 0 0.2rem; }
.verdict.ok { color: #9AD9A8; }
.verdict.no { color: #F0A3A3; }
.why { color: var(--muted); font-size: 0.86rem; margin: 0 0 1rem; }
.score { font-size: 1.05rem; font-weight: 600; color: var(--white); margin: 0.8rem 0 0.4rem; }

.tasks { margin: 0.6rem 0 1rem; }
.task {
  display: flex; align-items: center; gap: 0.8rem; padding: 0.65rem 0.85rem; margin-bottom: 0.4rem;
  border: 1px solid var(--line-soft); border-radius: 10px; background: var(--panel);
}
.task .tt { font-size: 0.95rem; }
.task .ts { margin-left: auto; font-size: 0.8rem; color: var(--muted); white-space: nowrap; }
.task.running { border-color: #6A6A6A; }
.task.running .ts, .task.retrying .ts { color: var(--white); }
.task.retrying { border-color: #6A6A6A; }
.task.done .ts { color: #9AD9A8; }
.task.warn .ts { color: #E6C77A; }
.task.failed .ts { color: #F0A3A3; }
.issue { color: var(--muted); font-size: 0.84rem; margin: 0 0 0.5rem 2rem; }

@media (max-width: 640px) {
  .hero { padding-top: 2rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

LOGO = (
    '<svg width="22" height="22" viewBox="0 0 22 22" fill="none" aria-hidden="true">'
    '<rect x="1" y="1" width="20" height="20" rx="6" stroke="#EDEDED" stroke-width="1.5"/>'
    '<path d="M7 7.5h8M7 11h8M7 14.5h5" stroke="#EDEDED" stroke-width="1.5" stroke-linecap="round"/>'
    "</svg>"
)


def topbar() -> None:
    st.markdown(f'<div class="topbar">{LOGO}<span class="name">Pagewise</span></div>',
                unsafe_allow_html=True)


def hero(title: str = "Work with your documents",
         sub: str = "An agent that searches, reads, quizzes you, and cites the page.") -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-title">{title}</div>'
        f'<div class="hero-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

ONE_CITE = re.compile(r"([\w\-.]+\.(?:pdf|txt|md))\s*,\s*pp?\.?\s*(\d+)", re.I)
# A parenthesis that holds nothing but citations, e.g. "(a.pdf, p.2; b.pdf, p.7)"
CITE_GROUP = re.compile(
    r"\(\s*((?:[\w\-.]+\.(?:pdf|txt|md)\s*,\s*pp?\.?\s*\d+\s*[;,]?\s*)+)\)", re.I
)


def _chip(m: "re.Match") -> str:
    return (
        f'<span class="cite"><span class="f">{m.group(1)}</span>'
        f'<span class="p">p.{m.group(2)}</span></span>'
    )


def render_answer(text: str) -> str:
    """Escape HTML, then turn '(file.pdf, p.4)' into a citation tag."""
    text = text.replace("<", "&lt;")
    text = CITE_GROUP.sub(lambda m: ONE_CITE.sub(_chip, m.group(1)).strip(), text)
    return ONE_CITE.sub(_chip, text)  # citations written without their own parentheses


def show_sources(sources: list) -> None:
    """Let the reader check the exact passages the answer was built from."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} passage{'s' if len(sources) != 1 else ''})"):
        for h in sources:
            text = h["text"]
            snippet = html.escape(text[:420]) + ("..." if len(text) > 420 else "")
            st.markdown(
                f'<div class="src"><span class="cite"><span class="f">{html.escape(h["source"])}</span>'
                f'<span class="p">p.{h["page"]}</span></span><p>{snippet}</p></div>',
                unsafe_allow_html=True,
            )


def cite_chip(source: str, page: int) -> str:
    return (f'<span class="cite"><span class="f">{html.escape(source)}</span>'
            f'<span class="p">p.{page}</span></span>')


def show_quiz(quiz: dict, key: str) -> None:
    """An interactive multiple-choice quiz: answer, check, see the score and the pages to revise."""
    done_key = f"{key}-done"
    done = st.session_state.get(done_key, False)
    st.markdown(f'<div class="frame-label">{html.escape(quiz["title"])}</div>', unsafe_allow_html=True)

    score, missed = 0, []
    for i, q in enumerate(quiz["questions"]):
        st.markdown(f"**{i + 1}. {html.escape(q['question'])}**")
        st.radio(f"Question {i + 1}", q["options"], index=None, key=f"{key}-q{i}",
                 disabled=done, label_visibility="collapsed")
        if done:
            right = q["options"][q["answer"]]
            chosen = st.session_state.get(f"{key}-q{i}")
            if chosen == right:
                score += 1
                verdict = '<div class="verdict ok">Correct</div>'
            else:
                missed.append(q)
                verdict = f'<div class="verdict no">Answer: {html.escape(right)}</div>'
            why = html.escape(q["explanation"]) if q["explanation"] else ""
            chip = cite_chip(q["source"], q["page"]) if q["source"] and q["page"] else ""
            st.markdown(f'{verdict}<div class="why">{why} {chip}</div>', unsafe_allow_html=True)

    if not done:
        if st.button("Check answers", key=f"{key}-check"):
            st.session_state[done_key] = True
            st.rerun()
    else:
        total = len(quiz["questions"])
        st.markdown(f'<div class="score">Score: {score} of {total}</div>', unsafe_allow_html=True)
        if not st.session_state.get(f"{key}-recorded"):
            rag_agent.record_quiz_result(quiz["title"], score, total, [q["question"] for q in missed])
            st.session_state[f"{key}-recorded"] = True
        if missed and st.button("Quiz me on what I missed", key=f"{key}-redo"):
            topics = "; ".join(q["question"] for q in missed)
            st.session_state.pending = (
                f"I got these quiz questions wrong: {topics}. "
                "Make a new 5-question quiz that practises these topics."
            )
            st.rerun()


def show_extras(answer: str, sources: list, steps: list, key: str) -> None:
    """Under an answer: quizzes, grounding check, the agent's plan and steps, and its sources."""
    for n, step in enumerate(steps):
        if "quiz" in step:
            show_quiz(step["quiz"], f"{key}-{n}")

    for w in rag_agent.grounding_report(answer, sources)[:3]:
        st.caption(f'Check this claim: "{w["claim"]}" ({w["cite"]}). {w["reason"]}')

    if steps:
        with st.expander(f"Agent steps ({len(steps)})"):
            plan = next((x["plan"] for x in steps if "plan" in x), None)
            if plan:
                items = "".join(f'<div class="plan-item">{i}. {html.escape(t)}</div>'
                                for i, t in enumerate(plan["steps"], 1))
                st.markdown(f'<div class="plan-title">Plan: {html.escape(plan["goal"])}</div>{items}',
                            unsafe_allow_html=True)
                st.markdown('<div class="plan-title" style="margin-top:0.9rem">What it did</div>',
                            unsafe_allow_html=True)
            rows = "".join(
                f'<div class="step"><span class="n">{i}</span><span>{html.escape(x["summary"])}</span>'
                f'<span class="sec">{x.get("seconds", 0)}s</span></div>'
                for i, x in enumerate(steps, 1)
            )
            st.markdown(rows, unsafe_allow_html=True)
    show_sources(sources)


STATUS_LABEL = {"queued": "Queued", "running": "Working", "retrying": "Retrying",
                "done": "Done", "warn": "Needs a check", "failed": "Failed"}


def progress_html(tasks: list) -> str:
    rows = "".join(
        f'<div class="task {t["status"]}"><span class="tt">{html.escape(t["title"])}</span>'
        f'<span class="ts">{STATUS_LABEL[t["status"]]}</span></div>'
        for t in tasks
    )
    return f'<div class="tasks">{rows}</div>'


def run_mission_live(goal: str) -> None:
    """Run a mission and show the task board updating as the agent works."""
    for k in [k for k in st.session_state if str(k).startswith("mission-")]:
        del st.session_state[k]  # forget the previous mission's quiz answers
    tasks: list = []
    stage, board = st.empty(), st.empty()
    result = None
    try:
        for ev in mission.run_mission(goal):
            kind = ev[0]
            if kind == "stage":
                stage.markdown(f'<div class="side-note">{html.escape(ev[1])}</div>', unsafe_allow_html=True)
            elif kind == "plan":
                tasks = [{"title": t["title"], "status": "queued"} for t in ev[1]]
            elif kind == "task":
                tasks[ev[1]]["status"] = ev[2]
            elif kind == "replan":
                tasks = tasks[: ev[1]] + [{"title": t["title"], "status": "queued"} for t in ev[2]]
            elif kind == "done":
                result = ev[1]
            board.markdown(progress_html(tasks), unsafe_allow_html=True)
    except Exception as e:
        stage.empty()
        st.error(str(e) if isinstance(e, RuntimeError) else friendly_error(e))
        return
    st.session_state.mission_result = result
    st.rerun()


def show_mission_result(res: dict) -> None:
    st.markdown(f'<div class="frame-label">Report for: {html.escape(res["goal"][:100])}</div>',
                unsafe_allow_html=True)
    st.markdown(render_answer(res["report"]), unsafe_allow_html=True)

    for n, quiz in enumerate(res["quizzes"]):
        show_quiz(quiz, f"mission-{n}")
    for w in res["weak_claims"][:3]:
        st.caption(f'Check this claim: "{w["claim"]}" ({w["cite"]}). {w["reason"]}')

    with st.expander("How the agent worked"):
        rows = ""
        for i, t in enumerate(res["tasks"], 1):
            retried = ", retried once" if t["attempts"] > 1 else ""
            rows += (f'<div class="step"><span class="n">{i}</span>'
                     f'<span>{html.escape(t["title"])}: {STATUS_LABEL[t["status"]].lower()}{retried}</span></div>')
            for issue in t["issues"][:2]:
                rows += f'<div class="issue">{html.escape(issue[:200])}</div>'
        review = res["review"]
        if review["complete"]:
            verdict = "The review found nothing missing."
        elif review.get("revised"):
            verdict = "The review found gaps (" + "; ".join(review["gaps"]) + "), and the agent filled them."
        else:
            verdict = "The review found gaps (" + "; ".join(review["gaps"]) + ")."
        rows += f'<div class="why" style="margin-top:0.8rem">{html.escape(verdict)}</div>'
        rows += (f'<div class="why">{res["model_calls"]} model calls in {res["seconds"]}s. '
                 f'Saved as the note "{html.escape(res["note_title"])}".</div>')
        st.markdown(rows, unsafe_allow_html=True)

    st.download_button("Download report", res["report"], file_name="mission-report.md", key="mission-dl")
    show_sources(res["sources"])


MISSION_EXAMPLES = {
    "Exam prep": "Prepare me for an exam on these documents: summarize the key topics, then quiz me on them",
    "Weak spots": "Using what you remember about my quiz results, build a focused revision plan and quiz me on my weak topics",
    "Key facts": "Extract the most important dates, names and numbers from these documents and explain why each matters",
}


def render_mission() -> None:
    st.markdown('<div class="frame-label">Mission</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-note" style="margin-bottom:0.7rem">Give the agent a goal. It plans, works through '
        "the tasks on its own, checks each result against the pages, fixes what fails, and hands back a report. "
        "It can take a minute or two.</div>",
        unsafe_allow_html=True,
    )
    result = st.session_state.get("mission_result")
    goal = st.text_area("Goal", key="mission_goal", height=96, label_visibility="collapsed",
                        placeholder="Prepare me for an exam: summarize the key topics, then quiz me on them")
    if not goal.strip() and not result:
        cols = st.columns(len(MISSION_EXAMPLES))
        for col, (label, text) in zip(cols, MISSION_EXAMPLES.items()):
            col.button(label, key=f"ex-{label}", use_container_width=True,
                       on_click=lambda t=text: st.session_state.update(mission_goal=t))
    if st.button("Start mission", key="mission_start") and goal.strip():
        st.session_state.pop("mission_result", None)
        run_mission_live(goal.strip())
        return
    if result:
        show_mission_result(result)


def friendly_error(e: Exception) -> str:
    s = str(e)
    if "429" in s:
        return "The model provider's rate limit was reached. Wait a minute, then ask again."
    if "404" in s:
        return "The provider doesn't recognise the model name. Check LLM_MODEL in your app settings."
    if "401" in s or "403" in s:
        return "The provider rejected the API key. Check LLM_API_KEY in your app settings."
    return f"The question couldn't be answered: {s}"


def get_secret(name: str):
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return None


def stream_answer(question: str) -> tuple[str, list, list]:
    """Show the answer as it is written. Falls back to a normal request if streaming fails."""
    history = st.session_state.history
    start_len = len(history)
    box, note = st.empty(), st.empty()
    answer = ""
    note.markdown('<div class="side-note">Searching your documents</div>', unsafe_allow_html=True)
    try:
        for kind, payload in rag_agent.ask_stream(question, history):
            if kind == "text":
                answer += payload
                note.empty()
                box.markdown(render_answer(answer) + " ▌", unsafe_allow_html=True)
            elif kind == "reset":
                answer = ""
                box.empty()
            elif kind == "status":
                note.markdown(f'<div class="side-note">{html.escape(payload)}</div>',
                              unsafe_allow_html=True)
        note.empty()
        box.markdown(render_answer(answer), unsafe_allow_html=True)
        return answer, list(rag_agent.last_hits), list(rag_agent.last_steps)
    except Exception as e:
        del history[start_len:]  # drop the half-finished turn
        note.empty()
        box.empty()
        # Some providers can't stream with tools: retry once without streaming,
        # unless the error is about the key, the model or the rate limit.
        if not answer and not any(code in str(e) for code in ("429", "401", "403", "404")):
            try:
                with st.spinner("Searching your documents"):
                    text, _ = rag_agent.ask(question, history)
                box.markdown(render_answer(text), unsafe_allow_html=True)
                return text, list(rag_agent.last_hits), list(rag_agent.last_steps)
            except Exception as e2:
                del history[start_len:]
                e = e2
        message = friendly_error(e)
        box.markdown(render_answer(message), unsafe_allow_html=True)
        return message, [], []


# --------------------------------------------------------------------------
# Optional access code
# --------------------------------------------------------------------------

password = get_secret("APP_PASSWORD")
if password and not st.session_state.get("unlocked"):
    topbar()
    hero()
    code = st.text_input("Access code", type="password")
    if code:
        if hmac.compare_digest(code, str(password)):
            st.session_state.unlocked = True
            st.rerun()
        else:
            st.error("That code isn't right. Check it and try again.")
    st.stop()

# --------------------------------------------------------------------------
# API key
# --------------------------------------------------------------------------

api_key = get_secret("LLM_API_KEY")
if not api_key:
    api_key = st.sidebar.text_input("API key", type="password", help="A free Groq or Gemini key works.")
if not api_key:
    topbar()
    hero()
    st.markdown(
        '<div class="empty"><div class="t">Add an API key to begin</div>'
        "<p>Paste a free Groq or Gemini key in the sidebar. "
        "On a phone, open the sidebar with the arrow at the top left.</p></div>",
        unsafe_allow_html=True,
    )
    st.stop()
os.environ["LLM_API_KEY"] = api_key

# Import after the key is set: rag_agent creates its API client on import
# (it also reads LLM_BASE_URL and LLM_MODEL from the environment).
import mission  # noqa: E402
import rag_agent  # noqa: E402

# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------

st.session_state.setdefault("display", [])          # [(role, text)]
st.session_state.setdefault("history", [])          # messages sent to the model
st.session_state.setdefault("indexed_uploads", set())
st.session_state.setdefault("pending", None)        # a suggested question that was clicked


def library() -> dict[str, set[int]]:
    docs: dict[str, set[int]] = {}
    for c in rag_agent.index.chunks:
        docs.setdefault(c["source"], set()).add(c["page"])
    return docs


def handle_uploads(files) -> bool:
    """Save newly uploaded files and index them. Returns True if anything new was added."""
    st.session_state.indexed_uploads &= {(u.name, u.size) for u in files}
    new_files = [u for u in files if (u.name, u.size) not in st.session_state.indexed_uploads]
    if not new_files:
        return False
    rag_agent.DOCS_DIR.mkdir(exist_ok=True)
    with st.spinner("Indexing documents"):
        for u in new_files:
            safe_name = re.sub(r"[^\w.\-]+", "_", u.name)  # keeps citations readable
            (rag_agent.DOCS_DIR / safe_name).write_bytes(u.getbuffer())
            st.session_state.indexed_uploads.add((u.name, u.size))
        rag_agent.ingest()
    return True


# --------------------------------------------------------------------------
# Sidebar: library
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="side-title">Library</div>', unsafe_allow_html=True)
    if library():
        side_uploads = st.file_uploader(
            "Add documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="upload_side",
        )
        handle_uploads(side_uploads)

    docs = library()
    st.markdown('<div class="side-label">Documents</div>', unsafe_allow_html=True)
    if docs:
        rows = ""
        for name, pages in sorted(docs.items()):
            ext = name.rsplit(".", 1)[-1].lower()
            meta = f"{len(pages)} page{'s' if len(pages) != 1 else ''}" if ext == "pdf" else "text file"
            rows += (
                f'<div class="doc"><span class="ext">{html.escape(ext)}</span>'
                f'<div class="info"><div class="name">{html.escape(name)}</div>'
                f'<div class="meta">{meta}</div></div></div>'
            )
        st.markdown(rows, unsafe_allow_html=True)
        with st.expander("Remove a document"):
            target = st.selectbox("Document to remove", sorted(docs), label_visibility="collapsed")
            if st.button("Remove", key="remove-doc"):
                rag_agent.remove_document(target)
                st.rerun()
            st.caption("To add the same file again, clear it from the upload box first.")
    else:
        st.markdown('<div class="side-note">No documents yet. Add your first one on the main page.</div>', unsafe_allow_html=True)

    notes = sorted(rag_agent.NOTES_DIR.glob("*.md")) if rag_agent.NOTES_DIR.exists() else []
    if notes:
        st.markdown('<div class="side-label">Saved notes</div>', unsafe_allow_html=True)
        for note in notes:
            body = note.read_text(encoding="utf-8")
            with st.expander(note.stem.replace("_", " ")):
                st.markdown(body)
                st.download_button("Download", body, file_name=note.name, key=f"dl-{note.name}")

    with st.expander("What the agent remembers"):
        st.markdown(rag_agent.recall_memory())
        if st.button("Forget everything", key="forget"):
            rag_agent.forget_everything()
            st.rerun()

    if st.session_state.display and st.button("New conversation"):
        st.session_state.display = []
        st.session_state.history = []
        st.rerun()

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

topbar()

if not docs:
    hero()
    first_uploads = st.file_uploader(
        "Add a PDF, text or Markdown file to start",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key="upload_main",
    )
    if handle_uploads(first_uploads):
        st.rerun()
    st.markdown(
        '<div class="side-note" style="text-align:center;margin-top:0.8rem">'
        "Answers use only what is in your files.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

mode = st.radio("Mode", ["Chat", "Mission"], horizontal=True, key="mode", label_visibility="collapsed")
if mode == "Mission":
    render_mission()
    st.stop()

count = len(docs)
plural = "s" if count != 1 else ""
if st.session_state.display or st.session_state.pending:
    st.markdown(f'<div class="frame-label">Conversation with {count} document{plural}</div>',
                unsafe_allow_html=True)
else:
    hero("What would you like to do?", f"{count} document{plural} ready. Ask questions, get a quiz, or plan your revision.")

for idx, (role, text, sources, steps) in enumerate(st.session_state.display):
    with st.chat_message(role):
        st.markdown(render_answer(text) if role == "assistant" else html.escape(text),
                    unsafe_allow_html=True)
        if role == "assistant":
            show_extras(text, sources, steps, key=f"m{idx}")

STARTERS = {
    "Summarize": "Summarize these documents",
    "Quiz me": "Quiz me with 5 questions from these documents",
    "Study plan": "Make a 3-day revision plan from these documents and save it as a note",
}
if not st.session_state.display and not st.session_state.pending:
    cols = st.columns(len(STARTERS))
    for col, (label, prompt) in zip(cols, STARTERS.items()):
        with col:
            if st.button(label, key=f"starter-{label}", use_container_width=True):
                st.session_state.pending = prompt
                st.rerun()

question = st.chat_input("Ask about your documents")
if not question and st.session_state.pending:
    question, st.session_state.pending = st.session_state.pending, None

if question:
    st.session_state.display.append(("user", question, [], []))
    with st.chat_message("user"):
        st.markdown(html.escape(question), unsafe_allow_html=True)

    with st.chat_message("assistant"):
        answer, sources, steps = stream_answer(question)
        show_extras(answer, sources, steps, key=f"m{len(st.session_state.display)}")
    st.session_state.display.append(("assistant", answer, sources, steps))
    if any(step["tool"] == "save_note" for step in steps):
        st.rerun()  # refresh the sidebar so the new note shows up
