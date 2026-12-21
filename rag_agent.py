"""
Chat with your documents: a RAG agent with citations. Works with FREE LLM providers.

Setup:
    pip install openai chromadb pypdf

Pick ONE provider and set three environment variables:

  Groq (free tier, fast)  ->  key from https://console.groq.com
      LLM_API_KEY=your-groq-key
      LLM_BASE_URL=https://api.groq.com/openai/v1
      LLM_MODEL=llama-3.3-70b-versatile

  Google Gemini (free tier)  ->  key from https://aistudio.google.com
      LLM_API_KEY=your-gemini-key
      LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
      LLM_MODEL=gemini-2.5-flash        (use a current model name from Google's docs)

  Ollama (100% free, runs on your own computer)  ->  https://ollama.com
      ollama pull llama3.1
      LLM_API_KEY=ollama
      LLM_BASE_URL=http://localhost:11434/v1
      LLM_MODEL=llama3.1

Free-tier limits and model names change over time, so check each provider's docs.

Usage:
    1. Put your PDFs / .txt / .md files in a folder called ./docs
    2. python rag_agent.py            (indexes new files, then starts chat)
       python rag_agent.py ingest     (only index, no chat)

How it works:
    INGEST: file -> pages -> overlapping chunks -> local embeddings -> ChromaDB (on disk)
    CHAT:   question -> agent calls search_documents as needed -> retrieved chunks
            -> answer with (file, page) citations

Embeddings run locally through Chroma's default model, so only the answering step
uses an LLM provider.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import chromadb
from openai import OpenAI
from pypdf import PdfReader

MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 150    # shared characters between neighbouring chunks
TOP_K = 5              # chunks returned per search
MAX_STEPS = 8

client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("LLM_API_KEY") or "missing")
chroma = chromadb.PersistentClient(path=DB_DIR)
collection = chroma.get_or_create_collection(
    "documents", metadata={"hnsw:space": "cosine"}
)

# --------------------------------------------------------------------------
# 1. INGESTION
# --------------------------------------------------------------------------


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for a file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix in {".txt", ".md"}:
        return [(1, path.read_text(encoding="utf-8", errors="ignore"))]
    return []


def chunk_text(text: str) -> list[str]:
    text = " ".join(text.split())  # normalise whitespace
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return [c for c in chunks if len(c.strip()) > 30]


def file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def ingest() -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    files = [p for p in DOCS_DIR.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"}]
    if not files:
        print(f"No documents found. Add PDFs/.txt/.md files to ./{DOCS_DIR}/")
        return

    for path in files:
        h = file_hash(path)
        if collection.get(where={"file_hash": h}, limit=1)["ids"]:
            print(f"  skip (already indexed): {path.name}")
            continue

        ids, docs, metas = [], [], []
        for page_num, text in load_pages(path):
            for i, chunk in enumerate(chunk_text(text)):
                ids.append(f"{h}-{page_num}-{i}")
                docs.append(chunk)
                metas.append({"source": path.name, "page": page_num, "file_hash": h})

        if not docs:
            print(f"  warning: no text extracted from {path.name} (scanned PDF?)")
            continue

        for s in range(0, len(docs), 100):  # add in batches
            collection.add(
                ids=ids[s:s + 100], documents=docs[s:s + 100], metadatas=metas[s:s + 100]
            )
        print(f"  indexed: {path.name} ({len(docs)} chunks)")


# --------------------------------------------------------------------------
# 2. TOOLS
# --------------------------------------------------------------------------


def search_documents(query: str) -> str:
    if collection.count() == 0:
        return "The document library is empty."
    res = collection.query(query_texts=[query], n_results=TOP_K)
    parts = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        parts.append(f"[{meta['source']}, p.{meta['page']}]\n{doc}")
    return "\n\n---\n\n".join(parts)


def list_documents() -> str:
    metas = collection.get(include=["metadatas"])["metadatas"]
    names = sorted({m["source"] for m in metas})
    return "\n".join(names) if names else "No documents indexed."


TOOL_FUNCTIONS = {"search_documents": search_documents, "list_documents": list_documents}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Semantic search over the user's uploaded documents. Returns the most "
                "relevant passages with file name and page number. Call it several "
                "times with different queries if the first search is not enough."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List the names of all indexed documents.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYSTEM_PROMPT = """You are a document Q&A assistant.
- Answer ONLY from passages returned by your tools. Search before answering.
- Cite every claim like (report.pdf, p.4).
- If the documents do not contain the answer, say so plainly. Never guess or use outside knowledge.
- For broad or multi-part questions, search more than once with different queries.
- Keep answers clear and concise."""

# --------------------------------------------------------------------------
# 3. AGENT LOOP
# --------------------------------------------------------------------------


def ask(question: str, history: list) -> tuple[str, list]:
    history.append({"role": "user", "content": question})

    for _ in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=2000,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
            tools=TOOLS,
        )
        msg = response.choices[0].message

        assistant_entry = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
                for c in msg.tool_calls
            ]
        history.append(assistant_entry)

        # No tool requested -> the agent is done
        if not msg.tool_calls:
            return msg.content or "", history

        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
                print(f"  [tool] {call.function.name}({args})")
                out = TOOL_FUNCTIONS[call.function.name](**args)
            except Exception as e:  # let the model see the error and recover
                out = f"Error: {e}"
            history.append({"role": "tool", "tool_call_id": call.id, "content": out})

    return "I couldn't finish within the step limit. Try a more specific question.", history


def main() -> None:
    if not os.environ.get("LLM_API_KEY"):
        print("Set LLM_API_KEY (and optionally LLM_BASE_URL / LLM_MODEL). See the top of this file.")
        return
    print("Indexing documents...")
    ingest()
    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        return

    print("\nAsk questions about your documents. Type 'quit' to exit.\n")
    history: list = []
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if not q:
            continue
        answer, history = ask(q, history)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()
