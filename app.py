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

st.set_page_config(page_title="Pagewise", page_icon="📖", layout="centered")

# --------------------------------------------------------------------------
# Look and feel
# --------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap');

:root {
  --ink: #14213D;
  --muted: #5B6B8C;
  --paper: #F7F8FA;
  --panel: #EEF1F6;
  --rule: #D9DEE8;
  --mark: #FFE66D;
}

.stApp, .stMarkdown, .stButton button, label, input, textarea {
  font-family: 'Instrument Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  color: var(--ink);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 2.4rem; padding-bottom: 7rem; }

/* Header */
.brand {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 2.6rem; font-weight: 500; letter-spacing: -0.02em; line-height: 1.05;
  margin: 0; color: var(--ink);
}
.tagline { color: var(--muted); margin: 0.45rem 0 1.8rem; font-size: 1.02rem; max-width: 34rem; }

/* Chat */
[data-testid^="stChatMessageAvatar"] { display: none; }
[data-testid="stChatMessage"] { background: transparent; padding: 0.35rem 0; gap: 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--panel); border-radius: 12px; padding: 0.8rem 1rem; margin: 1.2rem 0 0.3rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stMarkdownContainer"] {
  font-family: 'Newsreader', Georgia, serif; font-size: 1.14rem; line-height: 1.7;
}

/* Page citations: the one memorable element */
.cite {
  display: inline-flex; align-items: stretch; border-radius: 6px; overflow: hidden;
  font-family: 'Instrument Sans', system-ui, sans-serif; font-size: 0.76rem; font-weight: 500;
  line-height: 1; vertical-align: 0.08em; margin: 0 0.12rem;
  box-shadow: 0 0 0 1px rgba(20, 33, 61, 0.14);
}
.cite .f { background: var(--mark); padding: 0.3rem 0.45rem; }
.cite .p { background: var(--ink); color: #fff; padding: 0.3rem 0.45rem; }

/* Sidebar library */
section[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--rule); }
.side-title { font-weight: 600; font-size: 1.05rem; margin: 0.2rem 0 0.7rem; }
.doc {
  display: flex; gap: 0.65rem; align-items: center; padding: 0.55rem 0.7rem;
  background: #fff; border: 1px solid var(--rule); border-radius: 10px; margin-bottom: 0.45rem;
}
.doc .ext { font-size: 0.72rem; font-weight: 600; background: var(--mark); border-radius: 4px; padding: 0.18rem 0.38rem; }
.doc .info { min-width: 0; }
.doc .name { font-size: 0.9rem; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.doc .meta { font-size: 0.78rem; color: var(--muted); }
.side-note { color: var(--muted); font-size: 0.88rem; }

/* Empty state */
.empty { border: 1px dashed #B7C0D3; border-radius: 14px; padding: 1.6rem 1.5rem; background: #fff; }
.empty .t { font-family: 'Newsreader', Georgia, serif; font-size: 1.45rem; font-weight: 500; margin: 0 0 0.4rem; }
.empty p { color: var(--muted); margin: 0; }

/* Controls */
.stButton > button {
  border-radius: 10px; border: 1px solid var(--rule); background: #fff; color: var(--ink);
  font-weight: 500; text-align: left; transition: border-color 0.15s;
}
.stButton > button:hover { border-color: var(--ink); background: #fff; color: var(--ink); }
.stButton > button:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
[data-testid="stChatInput"] { border-radius: 14px; border: 1px solid var(--rule); background: #fff; }
[data-testid="stChatInput"]:focus-within { border-color: var(--ink); }

@media (max-width: 640px) {
  .brand { font-size: 2.1rem; }
  .block-container { padding-top: 1.4rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def header() -> None:
    st.markdown(
        '<div class="brand">Pagewise</div>'
        '<p class="tagline">Ask a question about your documents. '
        "Every answer points to the page it came from.</p>",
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
    """Escape HTML, then turn '(file.pdf, p.4)' into a highlighted citation chip."""
    text = text.replace("<", "&lt;")
    text = CITE_GROUP.sub(lambda m: ONE_CITE.sub(_chip, m.group(1)).strip(), text)
    return ONE_CITE.sub(_chip, text)  # citations written without their own parentheses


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


# --------------------------------------------------------------------------
# Optional access code
# --------------------------------------------------------------------------

password = get_secret("APP_PASSWORD")
if password and not st.session_state.get("unlocked"):
    header()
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
    header()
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


# --------------------------------------------------------------------------
# Sidebar: library
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="side-title">Library</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Add documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    new_files = [u for u in uploads if (u.name, u.size) not in st.session_state.indexed_uploads]
    if new_files:
        rag_agent.DOCS_DIR.mkdir(exist_ok=True)
        with st.spinner("Indexing documents"):
            for u in new_files:
                safe_name = re.sub(r"[^\w.\-]+", "_", u.name)  # keeps citations readable
                (rag_agent.DOCS_DIR / safe_name).write_bytes(u.getbuffer())
                st.session_state.indexed_uploads.add((u.name, u.size))
            rag_agent.ingest()

    docs = library()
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
    else:
        st.markdown('<div class="side-note">No documents yet.</div>', unsafe_allow_html=True)

    if st.session_state.display and st.button("New conversation"):
        st.session_state.display = []
        st.session_state.history = []
        st.rerun()

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

header()

if not docs:
    st.markdown(
        '<div class="empty"><div class="t">Add a document to start</div>'
        "<p>Upload a PDF, text or Markdown file in the sidebar. "
        "Answers use only what is in your files, and each one cites its page.</p></div>",
        unsafe_allow_html=True,
    )
    st.stop()

for role, text in st.session_state.display:
    with st.chat_message(role):
        st.markdown(render_answer(text) if role == "assistant" else html.escape(text),
                    unsafe_allow_html=True)

STARTERS = [
    "Summarize these documents",
    "What are the key points?",
    "List any dates, amounts or deadlines",
]
if not st.session_state.display and not st.session_state.pending:
    st.markdown('<div class="side-note" style="margin-bottom:0.5rem">Try asking</div>',
                unsafe_allow_html=True)
    for s in STARTERS:
        if st.button(s, key=f"starter-{s}", use_container_width=True):
            st.session_state.pending = s
            st.rerun()

question = st.chat_input("Ask about your documents")
if not question and st.session_state.pending:
    question, st.session_state.pending = st.session_state.pending, None

if question:
    st.session_state.display.append(("user", question))
    with st.chat_message("user"):
        st.markdown(html.escape(question), unsafe_allow_html=True)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents"):
            history_len = len(st.session_state.history)
            try:
                answer, st.session_state.history = rag_agent.ask(question, st.session_state.history)
            except Exception as e:
                del st.session_state.history[history_len:]  # drop the half-finished turn
                answer = friendly_error(e)
        st.markdown(render_answer(answer), unsafe_allow_html=True)
    st.session_state.display.append(("assistant", answer))
