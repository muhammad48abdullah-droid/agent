"""
Pagewise agent: research and study over your own documents, with citations.
Works with FREE LLM providers.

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

import ast
import hashlib
import json
import math
import operator
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from openai import OpenAI
from pypdf import PdfReader

MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
DOCS_DIR = Path("docs")
INDEX_FILE = Path("index.json")
NOTES_DIR = Path("notes")
MEMORY_FILE = Path("memory.json")
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 150    # shared characters between neighbouring chunks
TOP_K = 5              # chunks returned per search
MAX_STEPS = 12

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
last_hits: list[dict] = []   # passages the agent read for the most recent question
last_steps: list[dict] = []  # tool calls the agent made for the most recent question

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
    pages: dict[str, set] = {}
    for c in index.chunks:
        pages.setdefault(c["source"], set()).add(c["page"])
    if not pages:
        return "No documents indexed."
    return "\n".join(f"{name} ({len(p)} pages)" for name, p in sorted(pages.items()))


def read_page(source: str, page: int) -> str:
    """Return the full text of one page of a document."""
    page = int(page)
    parts = [c for c in index.chunks if c["source"] == source and c["page"] == page]
    if not parts:
        pages = sorted({c["page"] for c in index.chunks if c["source"] == source})
        if not pages:
            return f"No document named {source}. Call list_documents to see the exact names."
        return f"{source} has no page {page}. Pages available: {pages[0]} to {pages[-1]}."
    text = " ".join(c["text"] for c in parts)
    last_hits[:] = [h for h in last_hits if not (h["source"] == source and h["page"] == page)]
    last_hits.append({"source": source, "page": page, "text": text})
    return f"[{source}, p.{page}]\n{text[:6000]}"


def save_note(title: str, content: str) -> str:
    """Save a study note (summary, quiz, plan) so the user can read and download it later."""
    NOTES_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^\w\-]+", "_", title.strip())[:60].strip("_") or "note"
    (NOTES_DIR / f"{slug}.md").write_text(f"# {title}\n\n{content}\n", encoding="utf-8")
    return f"Saved note '{title}'. The user can find it under Saved notes in the sidebar."


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    """Safely evaluate a math expression (no eval)."""
    return str(_eval(ast.parse(expression, mode="eval").body))


def wikipedia_lookup(topic: str) -> str:
    """Short background summary from Wikipedia, for things the documents don't cover."""
    try:
        headers = {"User-Agent": "Pagewise/1.0 (study agent)"}
        search_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "opensearch", "search": topic, "limit": 1, "format": "json"}
        )
        with urllib.request.urlopen(urllib.request.Request(search_url, headers=headers), timeout=10) as r:
            titles = json.load(r)[1]
        if not titles:
            return "No Wikipedia article found for that topic."
        summary_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(
            titles[0].replace(" ", "_")
        )
        with urllib.request.urlopen(urllib.request.Request(summary_url, headers=headers), timeout=10) as r:
            data = json.load(r)
        return f"Wikipedia, {data.get('title', titles[0])}:\n{data.get('extract', 'No summary available.')[:1500]}"
    except Exception as e:
        return f"Wikipedia lookup failed: {e}"


def load_memory() -> dict:
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        return {"notes": list(data.get("notes", [])), "quizzes": list(data.get("quizzes", []))}
    except Exception:
        return {"notes": [], "quizzes": []}


def _save_memory(memory: dict) -> None:
    MEMORY_FILE.write_text(json.dumps(memory), encoding="utf-8")


def remember(note: str) -> str:
    """Store a lasting fact about the user or their goals (exam date, weak topic, preference)."""
    memory = load_memory()
    note = str(note).strip()[:300]
    if note and note not in memory["notes"]:
        memory["notes"] = (memory["notes"] + [note])[-30:]
        _save_memory(memory)
    return "Remembered."


def record_quiz_result(title: str, score: int, total: int, missed: list) -> None:
    memory = load_memory()
    memory["quizzes"] = (memory["quizzes"] + [
        {"title": str(title)[:80], "score": int(score), "total": int(total),
         "missed": [str(m)[:160] for m in missed][:10]}
    ])[-20:]
    _save_memory(memory)


def recall_memory() -> str:
    """What the agent remembers from earlier sessions: facts, quiz scores, questions missed."""
    memory = load_memory()
    lines = [f"- {n}" for n in memory["notes"]]
    for q in memory["quizzes"][-5:]:
        lines.append(f"- Quiz '{q['title']}': {q['score']} of {q['total']}")
    missed = [m for q in memory["quizzes"][-5:] for m in q["missed"]][:8]
    if missed:
        lines.append("- Questions the user got wrong recently: " + " | ".join(missed))
    return "\n".join(lines) if lines else "Nothing remembered yet."


def forget_everything() -> None:
    if MEMORY_FILE.exists():
        MEMORY_FILE.unlink()


_extra: dict = {}  # a tool can attach structured data (plan, quiz) to its step through this


def make_plan(goal: str, steps: list) -> str:
    """Record the agent's plan so the user can see it."""
    if not isinstance(steps, list) or not steps:
        return "Error: provide a list of 3 to 6 short steps."
    _extra["plan"] = {"goal": str(goal), "steps": [str(x) for x in steps][:8]}
    return "Plan recorded. Now carry it out step by step with your tools."


def _answer_index(answer, options: list) -> int:
    """Accept 0-based numbers, letters (A-E) or the option text itself."""
    if isinstance(answer, int):
        return answer
    text = str(answer).strip()
    if text.isdigit():
        return int(text)
    if len(text) == 1 and text.upper() in "ABCDE":
        return "ABCDE".index(text.upper())
    for i, option in enumerate(options):
        if option.strip().lower() == text.lower():
            return i
    raise ValueError("unrecognised answer")


def create_quiz(title: str, questions: list) -> str:
    """Show the user an interactive multiple-choice quiz."""
    if not isinstance(questions, list) or not 1 <= len(questions) <= 10:
        return "Error: provide between 1 and 10 questions."
    clean = []
    for i, q in enumerate(questions, 1):
        try:
            options = [str(o) for o in q["options"]]
            answer = _answer_index(q["answer"], options)
            if not 2 <= len(options) <= 5 or not 0 <= answer < len(options):
                raise ValueError("bad options")
            clean.append(
                {
                    "question": str(q["question"]),
                    "options": options,
                    "answer": answer,
                    "source": str(q.get("source", "")),
                    "page": int(q.get("page", 0) or 0),
                    "explanation": str(q.get("explanation", "")),
                }
            )
        except Exception:
            return (
                f"Error: question {i} is invalid. Each question needs: question, options (2 to 5 "
                "strings), answer (index of the correct option, starting at 0), source, page, explanation."
            )
    _extra["quiz"] = {"title": str(title), "questions": clean}
    return (
        f"Quiz '{title}' with {len(clean)} questions is now shown to the user as an interactive quiz. "
        "Do not repeat the questions or answers. Reply with one short sentence."
    )


CITE_RE = re.compile(r"([\w\-.]+\.(?:pdf|txt|md))\s*,\s*pp?\.?\s*(\d+)", re.I)


def grounding_report(answer: str, sources: list, threshold: float = 0.4) -> list[dict]:
    """Heuristic check: for every sentence that cites a page, how much of its wording appears
    in the text the agent actually read from that page? Flags weakly supported claims."""
    pages: dict[tuple, list] = {}
    for h in sources:
        pages.setdefault((h["source"], int(h["page"])), []).append(h["text"])
    page_words = {k: set(tokenize(" ".join(v))) for k, v in pages.items()}

    flagged = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer):
        cites = CITE_RE.findall(sentence)
        if not cites:
            continue
        words = set(tokenize(CITE_RE.sub("", sentence)))
        if len(words) < 4:
            continue
        claim = sentence.strip()[:140]
        for source, page in cites:
            known = page_words.get((source, int(page)))
            if known is None:
                flagged.append({"claim": claim, "cite": f"{source} p.{page}",
                                "reason": "The agent did not read that page for this answer."})
                continue
            overlap = len(words & known) / len(words)
            if overlap < threshold:
                flagged.append({"claim": claim, "cite": f"{source} p.{page}",
                                "reason": f"Only {overlap:.0%} of its wording appears in what was read from that page."})
    return flagged


def describe_call(name: str, args: dict) -> str:
    """A short human-readable line for each tool call."""
    if name == "search_documents":
        return f'Searched the documents for "{args.get("query", "")}"'
    if name == "read_page":
        return f'Read {args.get("source", "")} page {args.get("page", "")}'
    if name == "list_documents":
        return "Checked which documents are available"
    if name == "save_note":
        return f'Saved the note "{args.get("title", "")}"'
    if name == "calculator":
        return f'Calculated {args.get("expression", "")}'
    if name == "wikipedia_lookup":
        return f'Looked up "{args.get("topic", "")}" on Wikipedia'
    if name == "remember":
        return f'Remembered: {str(args.get("note", ""))[:60]}'
    if name == "recall_memory":
        return "Recalled what it remembers about the user"
    if name == "make_plan":
        steps = args.get("steps")
        return f"Made a plan with {len(steps) if isinstance(steps, list) else 0} steps"
    if name == "create_quiz":
        return f'Created the quiz "{args.get("title", "")}"'
    return name


def run_tool(name: str, args) -> str:
    """Run one tool, record the step (with timing), and return the result or error as text."""
    _extra.clear()
    started = time.perf_counter()
    try:
        out = str(TOOL_FUNCTIONS[name](**args))
    except Exception as e:  # let the model see the error and recover
        out = f"Error: {e}"
    step = {
        "tool": name,
        "summary": describe_call(name, args if isinstance(args, dict) else {}),
        "seconds": round(time.perf_counter() - started, 1),
    }
    if not out.startswith("Error"):
        step.update(_extra)
    last_steps.append(step)
    return out


TOOL_FUNCTIONS = {
    "search_documents": search_documents,
    "list_documents": list_documents,
    "read_page": read_page,
    "save_note": save_note,
    "calculator": calculator,
    "wikipedia_lookup": wikipedia_lookup,
    "make_plan": make_plan,
    "create_quiz": create_quiz,
    "remember": remember,
    "recall_memory": recall_memory,
}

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

def _tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS += [
    _tool(
        "recall_memory",
        "Read what you remember about the user from earlier sessions: goals, exam dates, quiz scores "
        "and the questions they got wrong. Use it when planning study work.",
        {},
        [],
    ),
    _tool(
        "remember",
        "Store a lasting fact about the user or their goals (exam date, weak topic, preference) "
        "so you can use it in later sessions.",
        {"note": {"type": "string"}},
        ["note"],
    ),
    _tool(
        "make_plan",
        "Write a short plan (3 to 6 steps) before starting any multi-part task. The user can see it.",
        {"goal": {"type": "string"}, "steps": {"type": "array", "items": {"type": "string"}}},
        ["goal", "steps"],
    ),
    _tool(
        "create_quiz",
        "Show the user an interactive multiple-choice quiz that they can answer and score. "
        "Read the relevant pages first, and give the source file and page for every question.",
        {
            "title": {"type": "string"},
            "questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "options": {"type": "array", "items": {"type": "string"}},
                        "answer": {"type": "integer", "description": "Index of the correct option, starting at 0"},
                        "source": {"type": "string", "description": "Exact file name"},
                        "page": {"type": "integer"},
                        "explanation": {"type": "string", "description": "One sentence on why the answer is right"},
                    },
                    "required": ["question", "options", "answer"],
                },
            },
        },
        ["title", "questions"],
    ),
    _tool(
        "read_page",
        "Read the full text of one page of a document. Use it when search snippets are not "
        "enough, or to read a document page by page for summaries and quizzes.",
        {"source": {"type": "string", "description": "Exact file name from list_documents"},
         "page": {"type": "integer", "description": "Page number"}},
        ["source", "page"],
    ),
    _tool(
        "save_note",
        "Save a note (summary, quiz, revision plan) for the user to read and download later. "
        "Only call this when the user asks to save something.",
        {"title": {"type": "string"}, "content": {"type": "string", "description": "Full note text in Markdown, with citations"}},
        ["title", "content"],
    ),
    _tool(
        "calculator",
        "Evaluate a math expression such as '(12.5 * 4) / 3'.",
        {"expression": {"type": "string"}},
        ["expression"],
    ),
    _tool(
        "wikipedia_lookup",
        "Short background summary from Wikipedia, for topics the documents do not cover. "
        "Never cite it as a document page.",
        {"topic": {"type": "string"}},
        ["topic"],
    ),
]

SYSTEM_PROMPT = """You are Pagewise, a research and study agent that works over the user's own documents. You act through tools.

How to work:
- Simple question: search the documents, then answer.
- Bigger task (summary, quiz, comparison, revision plan, anything with several parts): first call make_plan with 3 to 6 short steps, then carry it out with several tool calls. Use list_documents to see what exists, search_documents for each topic or sub-question, and read_page to read pages in full when snippets are not enough. Gather enough material before you write.
- Facts from the documents must be cited like (report.pdf, p.4), using exact file names and page numbers that your tools returned.
- Use wikipedia_lookup only for background the documents lack. Say clearly when something comes from Wikipedia, and never cite it as a document page.
- To quiz the user, search and read only the pages you need (a few is enough), then call create_quiz. It shows an interactive quiz, so never write quiz questions or answers in plain text unless the user asks for a text version.
- Use recall_memory when planning study work or when the user mentions earlier quizzes or goals. Use remember to store lasting facts the user tells you (exam dates, weak topics, preferences).
- Use calculator for arithmetic.
- Call save_note only when the user asks to save something. Put the full content in it, including citations.
- If the documents do not contain the answer, say so. Never guess.
- Keep the final answer clear and concise. Use lists for quizzes and plans, and give quiz answers with their page citations."""

# --------------------------------------------------------------------------
# 4. AGENT LOOP
# --------------------------------------------------------------------------


def ask(question: str, history: list) -> tuple[str, list]:
    last_hits.clear()
    last_steps.clear()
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
            except Exception:
                args = {}
            print(f"  [tool] {call.function.name}({args})")
            out = run_tool(call.function.name, args)
            history.append({"role": "tool", "tool_call_id": call.id, "content": out})

    return "I couldn't finish within the step limit. Try a more specific question.", history


def ask_stream(question: str, history: list):
    """Like ask(), but yields events as they happen:
        ("status", text)  a tool is running
        ("text", chunk)   a piece of the answer
        ("reset", "")     discard text shown so far (the model went on to call a tool)
    The history list is updated in place."""
    last_hits.clear()
    last_steps.clear()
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
            except Exception:
                args = {}
            yield ("status", describe_call(c["name"], args))
            out = run_tool(c["name"], args)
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
