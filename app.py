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
import json
import os
import re

import streamlit as st

import guardrails
import memory
import schemas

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

.cite .s { padding: 0.3rem 0.5rem; color: var(--muted); border-left: 1px solid #343434; }
.nf { display: inline-block; font-size: 0.78rem; font-weight: 600; color: #F0A3A3; border: 1px solid #5A2E2E;
      border-radius: 6px; padding: 0.08rem 0.4rem; }
.diff { font-size: 0.72rem; border: 1px solid #3A3A3A; border-radius: 5px; padding: 0.04rem 0.35rem;
        color: var(--muted); margin-left: 0.3rem; }
.chunk { border: 1px solid var(--line-soft); border-radius: 10px; padding: 0.6rem 0.75rem; margin: 0.4rem 0; background: var(--panel); }
.chunk p { color: var(--muted); font-size: 0.86rem; margin: 0.4rem 0 0; line-height: 1.5; }
.code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.76rem; color: var(--muted); word-break: break-all; }
.task.fallback .ts { color: var(--white); }
.task.fallback { border-color: #6A6A6A; }
[data-testid="stProgress"] * { color: var(--muted) !important; }
[data-testid="stTabs"] button, [data-testid="stTabs"] button p { color: var(--muted) !important; }
[data-testid="stTabs"] button[aria-selected="true"], [data-testid="stTabs"] button[aria-selected="true"] p { color: var(--white) !important; }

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

_ITEM = r"[\w\-.]+\.(?:pdf|txt|md)\s*,\s*pp?\.?\s*\d+(?:\s*,\s*\u00a7[^()\];]+)?"
ITEM_RE = re.compile(r"([\w\-.]+\.(?:pdf|txt|md))\s*,\s*pp?\.?\s*(\d+)(?:\s*,\s*\u00a7\s*([^()\];]+?))?(?=\s*[;)]|\s*$)", re.I)
# A parenthesis that holds nothing but citations, e.g. "(a.pdf, p.2, §Intro; b.pdf, p.7)"
CITE_PAREN = re.compile(rf"\(\s*({_ITEM}(?:\s*;\s*{_ITEM})*)\s*\)", re.I)
BARE_RE = re.compile(r"([\w\-.]+\.(?:pdf|txt|md))\s*,\s*pp?\.?\s*(\d+)", re.I)
NF_RE = re.compile(r"\*\*Not found in document\.\*\*|Not found in document\.")
NF_HTML = '<span class="nf">Not found in document.</span>'


def _chip(m: "re.Match") -> str:
    section = ""
    if m.re.groups >= 3 and m.group(3):
        section = f'<span class="s">{m.group(3).strip()}</span>'
    return (f'<span class="cite"><span class="f">{m.group(1)}</span>'
            f'<span class="p">p.{m.group(2)}</span>{section}</span>')


def render_answer(text: str) -> str:
    """Escape HTML, drop external links and images, turn citations into tags and mark unsupported claims."""
    text = guardrails.strip_external_links(text).replace("<", "&lt;")
    text = CITE_PAREN.sub(lambda m: ITEM_RE.sub(_chip, m.group(1)).strip(), text)
    text = BARE_RE.sub(_chip, text)
    return NF_RE.sub(NF_HTML, text)


def cite_chip(source: str, page: int, section: str | None = None) -> str:
    sec = f'<span class="s">{html.escape(section)}</span>' if section else ""
    return (f'<span class="cite"><span class="f">{html.escape(source)}</span>'
            f'<span class="p">p.{page}</span>{sec}</span>')


def show_sources(sources: list) -> None:
    """Let the reader check the exact passages an answer was built from."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} passage{'s' if len(sources) != 1 else ''})"):
        for h in sources:
            text = h["text"]
            snippet = html.escape(text[:420]) + ("..." if len(text) > 420 else "")
            st.markdown(f'<div class="src">{cite_chip(h["source"], h["page"], h.get("section"))}<p>{snippet}</p></div>',
                        unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Quiz: answer, grade with the grade_attempt tool, update mastery
# --------------------------------------------------------------------------

def practice_weak(topics: list) -> None:
    """Button callback: set up a mission that practises the weak topics."""
    st.session_state.mission_goal = "Quiz me on my weak topics: " + "; ".join(topics)
    st.session_state.mode = "Mission"
    st.session_state.mission_result = None
    st.session_state.mission_draft = None
    st.session_state.mission_refusal = None


def show_quiz(quiz: dict, key: str) -> None:
    """An interactive quiz. Grading is done by the grade_attempt tool (no model), and only the
    distilled per-topic result is saved to memory."""
    done_key = f"{key}-done"
    done = st.session_state.get(done_key, False)
    st.markdown(f'<div class="frame-label">{html.escape(quiz["title"])}</div>', unsafe_allow_html=True)
    info = quiz.get("verification")
    if info and info.get("unverified"):
        st.caption(f'{info["unverified"]} question(s) could not be verified against the document. '
                   "They are marked and not graded.")

    for i, q in enumerate(quiz["questions"]):
        diff = q.get("difficulty", "medium")
        flag = ' <span class="nf">unverified</span>' if q.get("verified") is False else ""
        st.markdown(f"**{i + 1}. {html.escape(q['question'])}** "
                    f'<span class="diff">{html.escape(diff)}</span>{flag}', unsafe_allow_html=True)
        st.radio(f"Question {i + 1}", q["options"], index=None, key=f"{key}-q{i}",
                 disabled=done, label_visibility="collapsed")

    if not done:
        if st.button("Check answers", key=f"{key}-check"):
            st.session_state[done_key] = True
            st.rerun()
        return

    answers = []
    for i, q in enumerate(quiz["questions"]):
        chosen = st.session_state.get(f"{key}-q{i}")
        answers.append(q["options"].index(chosen) if chosen in q["options"] else None)
    try:
        graded = tools.call_tool(tools.ToolContext("ui"), "grade_attempt", {"quiz": quiz, "answers": answers})
    except tools.ToolError as e:
        st.error(str(e))
        return

    for r, q in zip(graded["results"], quiz["questions"]):
        ref = r.get("page_ref") or {}
        chip = cite_chip(ref["source"], ref["page"], ref.get("section")) if ref.get("source") else ""
        if not r["counted"]:
            verdict, why = '<div class="verdict">Not graded</div>', f'<span class="nf">{html.escape(q["explanation"])}</span>'
        elif r["correct"]:
            verdict, why = '<div class="verdict ok">Correct</div>', html.escape(q["explanation"])
        else:
            picked = f" You chose: {html.escape(q['options'][r['chosen']])}." if r["chosen"] is not None else " No answer."
            verdict = f'<div class="verdict no">Answer: {html.escape(q["options"][r["answer"]])}.{picked}</div>'
            why = html.escape(q["explanation"])
        st.markdown(f'{verdict}<div class="why">{why} {chip}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="score">Score: {graded["score"]} of {graded["total"]}</div>', unsafe_allow_html=True)
    if not st.session_state.get(f"{key}-recorded") and graded["by_topic"]:
        memory.update_mastery(graded["by_topic"])
        st.session_state[f"{key}-recorded"] = True
    if graded["by_topic"]:
        lines = "".join(f'<div class="why" style="margin:0">{html.escape(t)}: {v["correct"]} of {v["total"]}</div>'
                        for t, v in graded["by_topic"].items())
        st.markdown(f'<div class="side-label">By topic</div>{lines}', unsafe_allow_html=True)
    if graded["weak_topics"]:
        st.button("Practice my weak topics", key=f"{key}-redo", on_click=practice_weak, args=(graded["weak_topics"],))


# --------------------------------------------------------------------------
# Chat: what appears under an answer
# --------------------------------------------------------------------------

def show_extras(answer: str, sources: list, steps: list, key: str) -> None:
    """Under a chat answer: quizzes, grounding check, the agent's plan and steps, and its sources."""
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


# --------------------------------------------------------------------------
# Mission: plan editor, live board, result with per-step artifacts
# --------------------------------------------------------------------------

STATUS_LABEL = {"queued": "Queued", "running": "Working", "retrying": "Retrying", "fallback": "Fallback",
                "done": "Done", "warn": "Needs a check", "failed": "Failed"}
KIND_HELP = {"summarize": "cited summary (map-reduce for big files)", "entities": "dates, terms, definitions",
             "quiz": "verified multiple-choice quiz", "research": "search and read, then report"}


def progress_html(tasks: list) -> str:
    rows = "".join(
        f'<div class="task {t["status"]}"><span class="tt">{html.escape(t["title"])}</span>'
        f'<span class="ts">{STATUS_LABEL[t["status"]]}</span></div>'
        for t in tasks
    )
    return f'<div class="tasks">{rows}</div>'


def run_mission_live(goal: str, tasks: list, skipped: list) -> None:
    """Run an approved plan and show the task board and map-reduce progress as the agent works."""
    for k in [k for k in st.session_state if str(k).startswith("mission-")]:
        del st.session_state[k]  # forget the previous mission's quiz answers
    board_tasks: list = []
    stage, board, bar = st.empty(), st.empty(), st.empty()
    result = None
    try:
        for ev in mission.run_mission(goal, tasks=tasks, skipped=skipped):
            kind = ev[0]
            if kind == "refused":
                stage.empty()
                st.warning(ev[1])
                return
            if kind == "stage":
                stage.markdown(f'<div class="side-note">{html.escape(ev[1])}</div>', unsafe_allow_html=True)
            elif kind == "plan":
                board_tasks = [{"title": t["title"], "status": "queued"} for t in ev[1]]
            elif kind == "task":
                board_tasks[ev[1]]["status"] = ev[2]
            elif kind == "replan":
                board_tasks = board_tasks[: ev[1]] + [{"title": t["title"], "status": "queued"} for t in ev[2]]
            elif kind == "progress":
                p = ev[1]
                frac = (p["done"] / max(p["total"], 1)) * (0.8 if p["stage"] == "map" else 0.2)
                frac += 0.8 if p["stage"] == "reduce" else 0.0
                verb = "Reading" if p["stage"] == "map" else "Merging"
                bar.progress(min(frac, 1.0), text=f'{verb}: {p["label"]} ({min(p["done"] + 1, p["total"])} of {p["total"]})')
            elif kind == "verify":
                s = ev[1]["stats"]
                stage.markdown(f'<div class="side-note">Fact check: {s["total"] - s["unsupported"]} of {s["total"]} '
                               f'claims backed by the document</div>', unsafe_allow_html=True)
            elif kind == "done":
                result = ev[1]
            board.markdown(progress_html(board_tasks), unsafe_allow_html=True)
    except Exception as e:
        stage.empty()
        st.error(str(e) if isinstance(e, RuntimeError) else friendly_error(e))
        return
    st.session_state.mission_result = result
    st.session_state.mission_draft = None
    st.rerun()


def show_step_artifacts(index: int, t: dict) -> None:
    """One step's artifacts: output, retrieved chunks, tool calls, model usage, checks."""
    tr, usage = t["trace"], t["trace"]["llm"]
    tokens = usage["prompt_tokens"] + usage["completion_tokens"]
    label = (f"{index}. {t['title']}  |  {t['kind']}  |  {STATUS_LABEL[t['status']].lower()}  |  "
             f"{tr['seconds']}s  |  {tokens} tokens")
    with st.expander(label):
        out, chunks, calls, model, checks = st.tabs(["Output", "Retrieved chunks", "Tool calls", "Model usage", "Checks"])
        with out:
            st.markdown(render_answer(t["text"]) or "No output.", unsafe_allow_html=True)
            st.caption(f"Instruction: {t['instruction']}")
        with chunks:
            if not tr["chunks"]:
                st.caption("This step retrieved no passages.")
            for c in tr["chunks"]:
                note = ' <span class="nf">instruction-like text removed</span>' if c.get("flagged") else ""
                snippet = html.escape(c["text"][:500]) + ("..." if len(c["text"]) > 500 else "")
                score = f' <span class="diff">score {c["score"]}</span>' if c.get("score") else ""
                st.markdown(f'<div class="chunk">{cite_chip(c["source"], c["page"], c.get("section"))}{score}{note}'
                            f"<p>{snippet}</p></div>", unsafe_allow_html=True)
        with calls:
            if not tr["tool_calls"]:
                st.caption("No tools were called.")
            rows = ""
            for n, c in enumerate(tr["tool_calls"], 1):
                err = f' <span class="nf">{html.escape(str(c["error"])[:120])}</span>' if c.get("error") else ""
                rows += (f'<div class="step"><span class="n">{n}</span><span>{html.escape(c["summary"] or c["tool"])}{err}</span>'
                         f'<span class="sec">{c["seconds"]}s</span></div>'
                         f'<div class="issue"><span class="code">{html.escape(json.dumps(c["args"], default=str)[:240])}</span></div>')
            st.markdown(rows, unsafe_allow_html=True)
        with model:
            rows = "".join(
                f'<div class="step"><span>{html.escape(e["label"])}</span><span class="sec">'
                f'{e["prompt_tokens"]} in, {e["completion_tokens"]} out, {e["seconds"]}s</span></div>'
                for e in usage["entries"])
            st.markdown(rows or "No model calls.", unsafe_allow_html=True)
            if usage["estimated"]:
                st.caption("Token counts are estimates (about 4 characters per token): the provider did not report usage.")
        with checks:
            if t["issues"]:
                st.markdown("".join(f'<div class="issue" style="margin-left:0">{html.escape(i)}</div>' for i in t["issues"]),
                            unsafe_allow_html=True)
            else:
                st.caption("Passed every check.")
            st.caption(f"Attempts: {t['attempts']}")
            if tr["citations"]:
                st.markdown("".join(cite_chip(c["source"], c["page"], c.get("section")) + " " for c in tr["citations"]),
                            unsafe_allow_html=True)


def show_mission_result(res: dict) -> None:
    st.markdown(f'<div class="frame-label">Report for: {html.escape(res["goal"][:100])}</div>', unsafe_allow_html=True)
    st.markdown(render_answer(res["report"]), unsafe_allow_html=True)

    s = res["verification"]["stats"]
    if s["total"]:
        backed = s["total"] - s["unsupported"]
        detail = []
        if s["auto_cited"]:
            detail.append(f'{s["auto_cited"]} citation(s) added')
        if s["corrected"]:
            detail.append(f'{s["corrected"]} corrected')
        st.caption(f'Fact check: {backed} of {s["total"]} claims are backed by the document'
                   + (f' ({", ".join(detail)})' if detail else "")
                   + (f'. {s["unsupported"]} marked "Not found in document."' if s["unsupported"] else "."))

    for n, quiz in enumerate(res["quizzes"]):
        show_quiz(quiz, f"mission-{n}")

    st.download_button("Download report", res["report"], file_name="mission-report.md", key="mission-dl")

    st.markdown('<div class="frame-label">How the agent worked</div>', unsafe_allow_html=True)
    for i, t in enumerate(res["tasks"], 1):
        show_step_artifacts(i, t)
    if res["skipped"]:
        st.caption("Skipped by you: " + ", ".join(res["skipped"]))

    review = res["review"]
    if review["complete"]:
        verdict = "The review found nothing missing."
    else:
        verdict = "The review found gaps (" + "; ".join(review["gaps"]) + ")" + (", and the agent filled them." if review.get("revised") else ".")
    est = " (estimated)" if res["tokens_estimated"] else ""
    st.caption(f'{verdict} {res["model_calls"]} model calls, {res["prompt_tokens"] + res["completion_tokens"]} tokens{est}, '
               f'{res["seconds"]}s. Saved as the note "{res["note_title"]}".')

    flagged = [c for c in res["verification"]["claims"] if c["status"] in ("unsupported", "corrected", "auto_cited")]
    if flagged:
        with st.expander(f"Fact-check details ({len(flagged)})"):
            for c in flagged:
                st.markdown(f'<div class="step"><span class="n">{c["status"].replace("_", " ")}</span>'
                            f'<span>{html.escape(c["claim"])}</span></div>', unsafe_allow_html=True)
    show_sources(res["sources"])


MISSION_EXAMPLES = {
    "Exam prep": "Prepare me for an exam on these documents: summarize the key topics, list the key terms, then quiz me",
    "Weak spots": "Using what you remember about my quiz results, build a focused revision plan and quiz me on my weak topics",
    "Key facts": "Extract the most important dates, names and numbers from these documents and explain why each matters",
}


def show_plan_editor(draft: dict) -> None:
    """Edit, skip or approve the planned steps before anything runs."""
    st.markdown('<div class="frame-label">Proposed plan</div>', unsafe_allow_html=True)
    st.caption("Edit any step, untick Run to skip it, or add a row. Nothing runs until you approve.")
    for note in draft.get("notes", []):
        st.warning(note)
    rows = [{"Run": True, "Title": t["title"], "Kind": t["kind"], "Instruction": t["instruction"]} for t in draft["tasks"]]
    edited = st.data_editor(
        rows, num_rows="dynamic", hide_index=True, use_container_width=True, key=f"plan_editor_{draft['id']}",
        column_config={
            "Run": st.column_config.CheckboxColumn("Run", default=True),
            "Title": st.column_config.TextColumn("Title", required=True),
            "Kind": st.column_config.SelectboxColumn("Kind", options=list(schemas.STEP_KINDS), default="research", required=True,
                                                      help=" | ".join(f"{k}: {v}" for k, v in KIND_HELP.items())),
            "Instruction": st.column_config.TextColumn("Instruction", width="large", required=True),
        },
    )
    records = edited.to_dict("records") if hasattr(edited, "to_dict") else list(edited)

    approved, skipped = [], []
    for r in records:
        title, instruction = r.get("Title"), r.get("Instruction")
        if not (isinstance(title, str) and title.strip() and isinstance(instruction, str) and instruction.strip()):
            continue
        if r.get("Run") is False:
            skipped.append(title.strip())
        else:
            kind = r.get("Kind") if r.get("Kind") in schemas.STEP_KINDS else "research"
            approved.append({"title": title.strip()[:80], "kind": kind, "instruction": instruction.strip()[:500], "run": True})

    left, right = st.columns(2)
    if left.button("Approve and run", key="plan_approve", use_container_width=True):
        if not approved:
            st.warning("Tick at least one step to run.")
        else:
            st.session_state.pop("mission_result", None)
            run_mission_live(draft["goal"], approved, skipped)
    if right.button("Discard plan", key="plan_discard", use_container_width=True):
        st.session_state.mission_draft = None
        st.rerun()


def render_mission() -> None:
    st.markdown('<div class="frame-label">Mission</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-note" style="margin-bottom:0.7rem">Give the agent a goal. It proposes a plan that you can '
        "edit, skip or approve. Then it works through the steps, checks every claim against the pages, and hands back a report.</div>",
        unsafe_allow_html=True,
    )
    result = st.session_state.get("mission_result")
    draft = st.session_state.get("mission_draft")
    goal = st.text_area("Goal", key="mission_goal", height=96, label_visibility="collapsed",
                        placeholder="Prepare me for an exam: summarize the key topics, then quiz me on them")
    if not goal.strip() and not result and not draft:
        cols = st.columns(len(MISSION_EXAMPLES))
        for col, (label, text) in zip(cols, MISSION_EXAMPLES.items()):
            col.button(label, key=f"ex-{label}", use_container_width=True,
                       on_click=lambda t=text: st.session_state.update(mission_goal=t))

    if draft:
        show_plan_editor(draft)
        return

    if st.button("Plan mission", key="mission_plan") and goal.strip():
        st.session_state.pop("mission_result", None)
        st.session_state.mission_refusal = None
        with st.spinner("Checking the request and writing a plan"):
            proposal = mission.draft_plan(goal.strip())
        if proposal["ok"]:
            st.session_state.draft_counter = st.session_state.get("draft_counter", 0) + 1
            st.session_state.mission_draft = {"goal": goal.strip(), "tasks": proposal["tasks"],
                                              "notes": proposal["notes"], "id": st.session_state.draft_counter}
        else:
            st.session_state.mission_refusal = proposal["reason"]
        st.rerun()
    if st.session_state.get("mission_refusal"):
        st.warning(st.session_state.mission_refusal)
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
import tools  # noqa: E402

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


def ingest_notes_for(r: dict) -> list[str]:
    """Plain-language warnings about how well a file could be read."""
    notes, name = [], r["source"]
    if r["status"] in ("empty", "low_text"):
        hint = "OCR could not read it." if rag_agent.ocr_available() else "OCR is not enabled (see the README)."
        notes.append(f"{name}: no readable text. It looks like a scanned PDF. {hint}")
    elif r["status"] == "partial":
        notes.append(f"{name}: {len(r['low_text_pages'])} of {r['pages']} pages had little text and are not covered.")
    if r.get("ocr_pages"):
        notes.append(f"{name}: {r['ocr_pages']} page(s) were read with OCR.")
    if r["flagged_chunks"]:
        notes.append(f"{name}: {r['flagged_chunks']} passage(s) contained instruction-like text. "
                     "It is removed before any model sees it.")
    return notes


def handle_uploads(files) -> bool:
    """Save newly uploaded files and index them page by page with a progress bar.
    Returns True if anything new was added."""
    st.session_state.indexed_uploads &= {(u.name, u.size) for u in files}
    new_files = [u for u in files if (u.name, u.size) not in st.session_state.indexed_uploads]
    if not new_files:
        return False
    rag_agent.DOCS_DIR.mkdir(exist_ok=True)
    for u in new_files:
        safe_name = re.sub(r"[^\w.\-]+", "_", u.name)  # keeps citations readable
        (rag_agent.DOCS_DIR / safe_name).write_bytes(u.getbuffer())
        st.session_state.indexed_uploads.add((u.name, u.size))

    bar = st.progress(0.0, text="Starting")

    def on_progress(ev: dict) -> None:
        verb = "Building the search index for" if ev["stage"] == "index" else "Reading"
        bar.progress(min(ev["page"] / max(ev["pages"], 1), 1.0),
                     text=f'{verb} {ev["file"]}: page {ev["page"]} of {ev["pages"]}')

    reports = rag_agent.ingest(progress=on_progress)
    bar.empty()
    notes = [n for r in reports for n in ingest_notes_for(r)]
    st.session_state.ingest_notes = (st.session_state.get("ingest_notes", []) + notes)[-8:]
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
        status = rag_agent.library_status()
        for name, pages in sorted(docs.items()):
            ext = name.rsplit(".", 1)[-1].lower()
            meta = f"{len(pages)} page{'s' if len(pages) != 1 else ''}" if ext == "pdf" else "text file"
            m = status.get(name, {})
            extras = []
            if m.get("low_text_pages"):
                extras.append(f"{len(m['low_text_pages'])} blank")
            if m.get("flagged_chunks"):
                extras.append("injection text removed")
            if extras:
                meta += ", " + ", ".join(extras)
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

    for note_text in st.session_state.get("ingest_notes", []):
        st.caption(note_text)

    notes = sorted(rag_agent.NOTES_DIR.glob("*.md")) if rag_agent.NOTES_DIR.exists() else []
    if notes:
        st.markdown('<div class="side-label">Saved notes</div>', unsafe_allow_html=True)
        for note in notes:
            body = note.read_text(encoding="utf-8")
            with st.expander(note.stem.replace("_", " ")):
                st.markdown(body)
                st.download_button("Download", body, file_name=note.name, key=f"dl-{note.name}")

    with st.expander("Memory and preferences"):
        prefs = memory.get_preferences()
        lengths, levels = memory.PREF_ALLOWED["quiz_length"], memory.PREF_ALLOWED["difficulty"]
        n = st.selectbox("Questions per quiz", lengths, index=lengths.index(prefs["quiz_length"]), key="pref_n")
        d = st.selectbox("Quiz difficulty", levels, index=levels.index(prefs["difficulty"]), key="pref_d")
        if n != prefs["quiz_length"]:
            memory.set_preference("quiz_length", n)
        if d != prefs["difficulty"]:
            memory.set_preference("difficulty", d)
        st.markdown(memory.summary())
        st.caption("Only preferences, topic mastery scores and a few short facts are stored. "
                   "Never question text or document content.")
        if st.button("Forget everything", key="forget"):
            memory.forget_all()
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
