"""
Chat with your documents: a RAG agent with citations.

Setup:
    pip install anthropic chromadb pypdf
    export ANTHROPIC_API_KEY="your-key"

Usage:
    1. Put your PDFs / .txt / .md files in a folder called ./docs
    2. python rag_agent.py            (indexes new files, then starts chat)
       python rag_agent.py ingest     (only index, no chat)

How it works:
    INGEST: file -> pages -> overlapping chunks -> embeddings -> ChromaDB (saved on disk)
    CHAT:   question -> agent decides to call search_documents (as many times as it
            needs) -> retrieved chunks -> answer with (file, page) citations

Embeddings run locally through Chroma's default model (no extra API key needed;
the model downloads once on first run). Only the answering step uses Claude.
"""

import hashlib
import sys
from pathlib import Path

import anthropic
import chromadb
from pypdf import PdfReader

MODEL = "claude-sonnet-5-5"
DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 150    # shared characters between neighbouring chunks
TOP_K = 5              # chunks returned per search
MAX_STEPS = 8

client = anthropic.Anthropic()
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
# 2. TOOL: semantic search over the indexed documents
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
        "name": "search_documents",
        "description": (
            "Semantic search over the user's uploaded documents. Returns the most "
            "relevant passages with their file name and page number. Call it several "
            "times with different queries if the first search is not enough."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for"}},
            "required": ["query"],
        },
    },
    {
        "name": "list_documents",
        "description": "List the names of all indexed documents.",
        "input_schema": {"type": "object", "properties": {}},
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

    for step in range(1, MAX_STEPS + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=history,
        )
        history.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text"), history

        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [searching] {block.input.get('query', '')}")
            try:
                out, err = TOOL_FUNCTIONS[block.name](**block.input), False
            except Exception as e:
                out, err = f"Error: {e}", True
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": out,
                    "is_error": err,
                }
            )
        history.append({"role": "user", "content": results})

    return "I couldn't finish within the step limit. Try a more specific question.", history


def main() -> None:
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
