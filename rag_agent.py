"""
Chat with your documents: a RAG agent with citations. Works with FREE LLM providers.

Setup:
    pip install openai pypdf

Pick ONE provider and set the environment variables:

  Groq (free tier, fast)  ->  key from https://console.groq.com
      LLM_API_KEY=your-groq-key
      LLM_BASE_URL=https://api.groq.com/openai/v1
      LLM_MODEL=openai/gpt-oss-120b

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
    INGEST: file -> pages -> overlapping chunks -> saved to index.json
    CHAT:   question -> agent calls search_documents (BM25 keyword ranking) as needed
            -> retrieved chunks -> answer with (file, page) citations

Retrieval is BM25 keyword search implemented in pure Python: no embedding model,
no downloads, no vector database. The agent is told to search with specific keywords
and to retry with synonyms, which makes up for the lack of semantic matching.
"""

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

from openai import OpenAI
from pypdf import PdfReader

MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
DOCS_DIR = Path("docs")
INDEX_FILE = Path("index.json")
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 150    # shared characters between neighbouring chunks
TOP_K = 5              # chunks returned per search
MAX_STEPS = 8

client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("LLM_API_KEY") or "missing")

# --------------------------------------------------------------------------
# 1. SEARCH INDEX (BM25, pure Python)
# --------------------------------------------------------------------------

STOPWORDS = set(
    "a an and are as at be been but by can did do does for from had has have how i if in "
    "into is it its of on or so such than that the their then there these they this to "
    "was we were what when where which who why will with you your about".split()
)


SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ness", "ies", "ied", "ed", "es", "ly", "s")


def stem(token: str) -> str:
    """Very light stemming so word forms match (deliveries -> delivery, refunded -> refund)."""
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
    return token


def tokenize(text: str) -> list[str]:
    return [
        stem(t) for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS and len(t) > 1
    ]


class Index:
    """Stores chunks on disk and ranks them with BM25."""

    K1, B = 1.5, 0.75
    BIGRAM_BONUS = 1.5

    def __init__(self, path: Path):
        self.path = path
        self.chunks: list[dict] = []
        if path.exists():
            try:
                self.chunks = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self.chunks = []
        self._build()

    def _build(self) -> None:
        self.tokens = [tokenize(c["text"]) for c in self.chunks]
        self.tf = [Counter(t) for t in self.tokens]
        self.bigrams = [set(zip(t, t[1:])) for t in self.tokens]
        self.lengths = [len(t) for t in self.tokens]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def has_file(self, file_hash: str) -> bool:
        return any(c["file_hash"] == file_hash for c in self.chunks)

    def add(self, new_chunks: list[dict]) -> None:
        self.chunks.extend(new_chunks)
        self.path.write_text(json.dumps(self.chunks), encoding="utf-8")
        self._build()

    def remove_source(self, source: str) -> None:
        self.chunks = [c for c in self.chunks if c["source"] != source]
        self.path.write_text(json.dumps(self.chunks), encoding="utf-8")
        self._build()

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        q_terms = list(dict.fromkeys(tokenize(query)))  # unique, order kept
        q_pairs = set(zip(q_terms, q_terms[1:]))
        scored = []
        for i, counts in enumerate(self.tf):
            score = 0.0
            for t in q_terms:
                f = counts.get(t, 0)
                if not f:
                    continue
                norm = f + self.K1 * (1 - self.B + self.B * self.lengths[i] / self.avg_len)
                score += self.idf.get(t, 0.0) * f * (self.K1 + 1) / norm
            if score > 0:
                score += self.BIGRAM_BONUS * len(q_pairs & self.bigrams[i])
                scored.append((score, i))
        scored.sort(reverse=True)
        return [self.chunks[i] for _, i in scored[:k]]


index = Index(INDEX_FILE)
last_hits: list[dict] = []  # passages retrieved for the most recent question

# --------------------------------------------------------------------------
# 2. INGESTION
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
    """Pack whole sentences into chunks of about CHUNK_SIZE characters, repeating the last
    sentence at the start of the next chunk so ideas that straddle a boundary stay findable."""
    text = " ".join(text.split())  # normalise whitespace
    if not text:
        return []

    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        while len(sentence) > CHUNK_SIZE:  # very long run without punctuation: cut at a space
            cut = sentence.rfind(" ", 0, CHUNK_SIZE)
            cut = cut if cut > CHUNK_SIZE // 2 else CHUNK_SIZE
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].lstrip()
        if sentence:
            pieces.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        if current and size + len(piece) + 1 > CHUNK_SIZE:
            chunks.append(" ".join(current))
            last = current[-1]
            current = [last] if len(last) <= CHUNK_OVERLAP * 2 else []
            size = sum(len(x) + 1 for x in current)
        current.append(piece)
        size += len(piece) + 1
    if current:
        chunks.append(" ".join(current))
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
        if index.has_file(h):
            print(f"  skip (already indexed): {path.name}")
            continue

        new_chunks = []
        for page_num, text in load_pages(path):
            for chunk in chunk_text(text):
                new_chunks.append(
                    {"source": path.name, "page": page_num, "file_hash": h, "text": chunk}
                )

        if not new_chunks:
            print(f"  warning: no text extracted from {path.name} (scanned PDF?)")
            continue

        index.add(new_chunks)
        print(f"  indexed: {path.name} ({len(new_chunks)} chunks)")


def remove_document(name: str) -> None:
    """Drop a document from the index and delete its stored file."""
    index.remove_source(name)
    path = DOCS_DIR / name
    if path.exists():
        path.unlink()


# --------------------------------------------------------------------------
# 3. TOOLS
# --------------------------------------------------------------------------


def search_documents(query: str) -> str:
    if not index.chunks:
        return "The document library is empty."
    hits = index.search(query)
    last_hits.extend(h for h in hits if h not in last_hits)
    if not hits:
        return "No matching passages. Try different keywords or synonyms."
    return "\n\n---\n\n".join(f"[{h['source']}, p.{h['page']}]\n{h['text']}" for h in hits)


def list_documents() -> str:
    names = sorted({c["source"] for c in index.chunks})
    return "\n".join(names) if names else "No documents indexed."


TOOL_FUNCTIONS = {"search_documents": search_documents, "list_documents": list_documents}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Keyword search over the user's uploaded documents. Returns the best "
                "matching passages with file name and page number. Use specific keywords "
                "(names, terms, numbers), not full sentences. If nothing useful comes "
                "back, retry with synonyms or related terms, and search several times "
                "for broad questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords to look for"}
                },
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
- Search with short, specific keywords. If results are poor, retry with synonyms or related terms.
- Cite every claim like (report.pdf, p.4).
- If the documents do not contain the answer after a couple of searches, say so plainly. Never guess or use outside knowledge.
- For broad or multi-part questions, search more than once with different queries.
- Keep answers clear and concise."""

# --------------------------------------------------------------------------
# 4. AGENT LOOP
# --------------------------------------------------------------------------


def ask(question: str, history: list) -> tuple[str, list]:
    last_hits.clear()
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


def ask_stream(question: str, history: list):
    """Like ask(), but yields events as they happen:
        ("status", text)  a tool is running
        ("text", chunk)   a piece of the answer
        ("reset", "")     discard text shown so far (the model went on to call a tool)
    The history list is updated in place."""
    last_hits.clear()
    history.append({"role": "user", "content": question})

    for _ in range(MAX_STEPS):
        stream = client.chat.completions.create(
            model=MODEL,
            max_tokens=2000,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
            tools=TOOLS,
            stream=True,
        )
        text = ""
        calls: dict[int, dict] = {}
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                text += delta.content
                yield ("text", delta.content)
            for tc in getattr(delta, "tool_calls", None) or []:
                slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function:
                    if tc.function.name and not slot["name"]:
                        slot["name"] = tc.function.name
                    if tc.function.arguments:
                        slot["arguments"] += tc.function.arguments

        entry = {"role": "assistant", "content": text}
        ordered = [calls[i] for i in sorted(calls)]
        if ordered:
            entry["tool_calls"] = [
                {
                    "id": c["id"] or f"call_{n}",
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                }
                for n, c in enumerate(ordered)
            ]
        history.append(entry)

        if not ordered:  # no tool requested -> the answer is complete
            return

        yield ("reset", "")
        for n, c in enumerate(ordered):
            try:
                args = json.loads(c["arguments"] or "{}")
                yield ("status", f'Searching for "{args.get("query", "")}"' if args.get("query")
                       else "Checking the library")
                out = TOOL_FUNCTIONS[c["name"]](**args)
            except Exception as e:  # let the model see the error and recover
                out = f"Error: {e}"
            history.append({"role": "tool", "tool_call_id": c["id"] or f"call_{n}", "content": out})

    yield ("text", "I couldn't finish within the step limit. Try a more specific question.")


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
