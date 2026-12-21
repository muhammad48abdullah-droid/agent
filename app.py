"""
Streamlit web UI for the document Q&A (RAG) agent.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Deploy free: Streamlit Community Cloud -> App settings -> Secrets:
    LLM_API_KEY = "your-key"
    LLM_BASE_URL = "https://api.groq.com/openai/v1"
    LLM_MODEL = "llama-3.3-70b-versatile"
"""

import os

import streamlit as st

st.set_page_config(page_title="Chat with your documents", page_icon="📄", layout="centered")

# ---- API key: env var, Streamlit secrets, or typed in the sidebar ----------
api_key = os.environ.get("LLM_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["LLM_API_KEY"]
    except Exception:
        api_key = None
if not api_key:
    api_key = st.sidebar.text_input("LLM API key (e.g. free Groq or Gemini key)", type="password")
if not api_key:
    st.title("📄 Chat with your documents")
    st.info("Enter a free LLM API key (Groq or Gemini) in the sidebar to start.")
    st.stop()
os.environ["LLM_API_KEY"] = api_key

# Import after the key is set, because rag_agent creates the API client on import (it also reads LLM_BASE_URL / LLM_MODEL)
import rag_agent  # noqa: E402

# ---- Session state ----------------------------------------------------------
if "display" not in st.session_state:
    st.session_state.display = []   # [(role, text)] shown in the chat window
if "history" not in st.session_state:
    st.session_state.history = []   # full message history sent to the model
if "indexed_uploads" not in st.session_state:
    st.session_state.indexed_uploads = set()

# ---- Sidebar: upload + library ---------------------------------------------
with st.sidebar:
    st.header("Your documents")
    uploads = st.file_uploader(
        "Upload PDF, TXT or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    new_files = [u for u in uploads if (u.name, u.size) not in st.session_state.indexed_uploads]
    if new_files:
        rag_agent.DOCS_DIR.mkdir(exist_ok=True)
        with st.spinner("Indexing documents..."):
            for u in new_files:
                (rag_agent.DOCS_DIR / u.name).write_bytes(u.getbuffer())
                st.session_state.indexed_uploads.add((u.name, u.size))
            rag_agent.ingest()
        st.success(f"Indexed {len(new_files)} new file(s).")

    st.markdown("**Library**")
    st.text(rag_agent.list_documents())

    if st.button("Clear conversation"):
        st.session_state.display = []
        st.session_state.history = []
        st.rerun()

# ---- Main chat --------------------------------------------------------------
st.title("📄 Chat with your documents")
st.caption("Answers come only from your uploaded files, with (file, page) citations.")

for role, text in st.session_state.display:
    with st.chat_message(role):
        st.markdown(text)

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.display.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            try:
                answer, st.session_state.history = rag_agent.ask(
                    question, st.session_state.history
                )
            except Exception as e:
                answer = f"Something went wrong: {e}"
        st.markdown(answer)
    st.session_state.display.append(("assistant", answer))
