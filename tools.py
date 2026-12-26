"""
Typed tools for Mission mode.

Each tool has a JSON schema, validates its arguments strictly, returns structured JSON, and is
only reachable from the step kinds that need it (SCOPES). Every call is traced with its arguments,
latency and the passages it retrieved, which is what the UI shows when you open a step.

    search_doc          BM25 search -> typed chunks with page and section
    read_page           one full page
    list_documents      what is in the library
    extract_entities    dates, numbers, acronyms, definitions and key terms, with page references (no model)
    generate_quiz_json  strict-JSON quiz written from retrieved passages, then verified
    grade_attempt       deterministic grading of a user's answers, with weak topics (no model)
"""

import json
import re
import time
from collections import Counter

import guardrails
import llm
import rag_agent as ra
import schemas
import verify as vf


class ToolError(Exception):
    """A tool refused or failed in a way the caller can understand and recover from."""


# --------------------------------------------------------------------------
# Call context and tracing
# --------------------------------------------------------------------------

class ToolContext:
    """Which tools a step may use, plus everything it did (the trace)."""

    def __init__(self, scope: str):
        self.scope_name = scope
        self.allowed = set(SCOPES[scope])
        self.tool_calls: list[dict] = []
        self.chunks: dict[str, dict] = {}
        self.quizzes: list[dict] = []

    def record_chunks(self, chunks: list[dict]) -> None:
        for c in chunks:
            self.chunks.setdefault(c["id"], c)

    def sources(self) -> list[dict]:
        """Retrieved passages in the shape the rest of the app uses for citations and grounding."""
        return [{"source": c["source"], "page": c["page"], "section": c.get("section"), "text": c["text"]}
                for c in self.chunks.values()]


# --------------------------------------------------------------------------
# Argument validation (a small, strict subset of JSON Schema)
# --------------------------------------------------------------------------

_TYPES = {"string": str, "integer": int, "array": list, "object": dict, "boolean": bool}


def validate_args(schema: dict, args) -> list[str]:
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    errors = []
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            errors.append(f"missing required argument '{name}'")
    for name, value in args.items():
        if name not in props:
            errors.append(f"unknown argument '{name}'")
            continue
        spec = props[name]
        expected = _TYPES.get(spec.get("type"))
        if expected and (not isinstance(value, expected) or (expected is int and isinstance(value, bool))):
            errors.append(f"'{name}' must be of type {spec['type']}")
            continue
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"'{name}' must be one of {spec['enum']}")
        if spec.get("type") == "integer":
            if "minimum" in spec and value < spec["minimum"]:
                errors.append(f"'{name}' must be at least {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                errors.append(f"'{name}' must be at most {spec['maximum']}")
    return errors


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

def _chunk_view(score: float, c: dict) -> dict:
    text, removed = guardrails.sanitize_passage(c["text"])
    return {"id": c["id"], "source": c["source"], "page": c["page"], "section": c.get("section"),
            "score": score, "text": text, "flagged": removed > 0}


def search_doc(ctx: ToolContext, query: str, top_k: int = 5, source: str | None = None,
               page_min: int | None = None, page_max: int | None = None) -> dict:
    hits = ra.index.search_scored(query, k=top_k, source=source, page_min=page_min, page_max=page_max)
    results = [_chunk_view(score, c) for score, c in hits]
    ctx.record_chunks(results)
    return {"query": query, "results": results}


def read_page(ctx: ToolContext, source: str, page: int) -> dict:
    parts = [c for c in ra.index.chunks if c["source"] == source and c["page"] == page]
    if not parts:
        pages = ra.index.pages_of(source)
        if not pages:
            raise ToolError(f"No document named {source}. Call list_documents for the exact names.")
        raise ToolError(f"{source} has no page {page}. Pages available: {pages[0]} to {pages[-1]}.")
    text, removed = guardrails.sanitize_passage(" ".join(c["text"] for c in parts)[:6000])
    section = next((c.get("section") for c in parts if c.get("section")), None)
    view = {"id": f"{source}:{page}", "source": source, "page": page, "section": section,
            "score": 0.0, "text": text, "flagged": removed > 0}
    ctx.record_chunks([view])
    return {"source": source, "page": page, "section": section, "text": text}


def list_documents(ctx: ToolContext) -> dict:
    docs = []
    status = ra.library_status()
    for name in sorted({c["source"] for c in ra.index.chunks}):
        docs.append({"source": name, "pages": len(ra.index.pages_of(name)),
                     "status": status.get(name, {}).get("status", "ok")})
    return {"documents": docs}


# ---- entities (deterministic) ----

_FULL_DATE = re.compile(r"\b(?:\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?,?\s+\d{4}"
                        r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b")
_YEAR = re.compile(r"\b(?:1[5-9]\d{2}|20\d{2})\b")
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:%|percent|million|billion|thousand|k\b|GB|MB|TB|ms|hours?|days?|weeks?|months?|years?)")
_ACRONYM = re.compile(r"\b[A-Z]{2,6}s?\b")
_DEFINITION = re.compile(r"\b([A-Z][\w\-]*(?:\s+[\w\-]+){0,3}?)\s+(?:is|are|means|refers to|is defined as)\s+(?:a|an|the)?\s*([^.]{12,180})\.")
_TERM = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b")
_ACRONYM_SKIP = {"THE", "AND", "FOR", "NOT", "BUT", "ARE", "WAS", "ALL", "CAN", "ANY", "PDF", "FAQ", "USA", "OK"}
_LEADING_SKIP = {"The", "A", "An", "In", "On", "Of", "It", "This", "These", "Those", "Our", "We", "For", "When", "If"}


def _strip_leading(term: str) -> str:
    words = term.split()
    while words and words[0] in _LEADING_SKIP:
        words.pop(0)
    return " ".join(words)


def extract_entities(ctx: ToolContext, source: str | None = None, page_min: int | None = None,
                     page_max: int | None = None, kinds: list | None = None, top_k: int = 30) -> dict:
    """Dates, numbers, acronyms, definitions and key terms with the page they first appear on.
    Pure pattern matching, so every entity is literally in the document."""
    wanted = set(kinds) if kinds else set(schemas.ENTITY_TYPES)
    found: dict[tuple, dict] = {}
    chunks_seen = 0

    def add(kind, text, chunk, definition=None):
        if kind not in wanted or not text:
            return
        key = (kind, text.lower())
        entry = found.setdefault(key, {"type": kind, "text": text, "count": 0, "chunk": chunk, "definition": definition})
        entry["count"] += 1

    for c in ra.index.chunks:
        if source and c["source"] != source:
            continue
        if page_min is not None and c["page"] < page_min or page_max is not None and c["page"] > page_max:
            continue
        chunks_seen += 1
        text, _ = guardrails.sanitize_passage(c["text"])
        for m in _FULL_DATE.finditer(text):
            add("date", m.group(0), c)
        for m in _YEAR.finditer(text):
            add("date", m.group(0), c)
        for m in _NUMBER.finditer(text):
            add("number", m.group(0).strip(), c)
        for m in _ACRONYM.finditer(text):
            if m.group(0).upper() not in _ACRONYM_SKIP:
                add("acronym", m.group(0), c)
        for m in _DEFINITION.finditer(text):
            term = _strip_leading(m.group(1))
            if term and len(term.split()) <= 4:
                add("definition", term, c, definition=m.group(2).strip())
        for m in _TERM.finditer(text):
            term = _strip_leading(m.group(0))
            if len(term.split()) >= 2:
                add("term", term, c)

    per_type = max(3, top_k // max(len(wanted), 1))
    entities = []
    for kind in schemas.ENTITY_TYPES:
        ranked = sorted((e for e in found.values() if e["type"] == kind),
                        key=lambda e: (-e["count"], e["chunk"]["page"]))
        for e in ranked[:per_type]:
            c = e["chunk"]
            item = {"type": kind, "text": e["text"], "count": e["count"],
                    "page_ref": schemas.make_page_ref(c["source"], c["page"], c.get("section"))}
            if e["definition"]:
                item["definition"] = e["definition"]
            entities.append(item)
            ctx.record_chunks([{"id": c["id"], "source": c["source"], "page": c["page"], "section": c.get("section"),
                                "score": 0.0, "text": c["text"], "flagged": False}])
    return {"entities": entities[:top_k], "searched_chunks": chunks_seen}


# ---- quiz generation (model writes, code validates and verifies) ----

QUIZ_SYSTEM = """ROLE: quiz_writer
You write exam questions strictly from the passages provided. """ + guardrails.UNTRUSTED_NOTICE + """
Return JSON only, with exactly this shape:
{"title": "...", "questions": [{"question": "...", "options": ["...", "...", "...", "..."], "answer": 0, "explanation": "one sentence of evidence", "difficulty": "easy|medium|hard", "page_ref": {"source": "file.pdf", "page": 4, "section": "heading or null"}}]}
Rules: exactly 4 options; "answer" is the 0-based index of the single correct option; wrong options must be plausible but clearly wrong according to the passages; every question must be answerable from the passage named in page_ref, using the exact source, page and section from that passage's tag; never ask about anything not in the passages."""


def _difficulty_plan(difficulty: str, n: int) -> str:
    if difficulty == "mixed":
        return f"a mix of easy, medium and hard questions across {n} questions"
    return f"all {n} questions at {difficulty} difficulty"


def generate_quiz_json(ctx: ToolContext, topic: str, num_questions: int = 5, difficulty: str = "mixed",
                       source: str | None = None) -> dict:
    hits = ra.index.search_scored(topic, k=8, source=source)
    if not hits:
        raise ToolError(guardrails.NOT_FOUND + " Nothing in the documents matches that topic.")
    views = [_chunk_view(score, c) for score, c in hits]
    ctx.record_chunks(views)
    allowed = {(v["source"], v["page"]) for v in views}
    passages = "\n\n".join(guardrails.wrap_passage(v, v["text"]) for v in views)
    user = (f"Topic: {topic}\nWrite {_difficulty_plan(difficulty, num_questions)}.\n\nPassages:\n{passages}")

    messages = [{"role": "system", "content": QUIZ_SYSTEM}, {"role": "user", "content": user}]
    quiz, errors = None, []
    for attempt in range(2):
        reply = llm.call(messages, max_tokens=2200, label="generate_quiz_json")
        data = _parse_json(reply.content)
        quiz, errors = schemas.normalize_quiz(data, allowed, max_questions=num_questions)
        if quiz and not errors:
            break
        if attempt == 0:  # one repair attempt, telling the model exactly what was wrong
            messages += [{"role": "assistant", "content": reply.content or ""},
                         {"role": "user", "content": "Your JSON had these problems: " + "; ".join(errors)[:600]
                          + ". Return the corrected full JSON only."}]
    if quiz is None:
        raise ToolError("The quiz could not be produced in the required format: " + "; ".join(errors)[:300])

    quiz = vf.verify_quiz(quiz)
    quiz["dropped_invalid"] = len(errors)
    ctx.quizzes.append(quiz)
    return {"quiz": quiz, "retrieved_passages": len(views)}


def _parse_json(text):
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


# ---- grading (deterministic, user in the loop) ----

def grade_attempt(ctx: ToolContext, quiz: dict, answers: list) -> dict:
    """Grade a user's answers. answers[i] is the chosen option's index (or text), or null if skipped.
    Questions the verifier could not support are excluded from the score and from mastery tracking."""
    questions = quiz.get("questions", [])
    if len(answers) != len(questions):
        raise ToolError(f"Expected {len(questions)} answers, got {len(answers)}.")
    results, by_topic = [], {}
    score = counted = 0
    for q, chosen in zip(questions, answers):
        idx = None
        if chosen is not None:
            try:
                idx = schemas._answer_index(chosen, q["options"])
            except Exception:
                idx = None
        counts = q.get("verified") is not False
        correct = idx == q["answer"]
        topic = schemas.topic_of(q)
        if counts:
            counted += 1
            score += int(correct)
            slot = by_topic.setdefault(topic, {"correct": 0, "total": 0})
            slot["total"] += 1
            slot["correct"] += int(correct)
        results.append({"id": q["id"], "correct": correct, "chosen": idx, "answer": q["answer"],
                        "topic": topic, "difficulty": q.get("difficulty"), "page_ref": q.get("page_ref"),
                        "counted": counts})
    weak = sorted(t for t, v in by_topic.items() if v["correct"] / v["total"] < 0.6)
    return {"score": score, "total": counted, "percent": round(100 * score / counted) if counted else 0,
            "results": results, "by_topic": by_topic, "weak_topics": weak,
            "excluded": len(questions) - counted}


# --------------------------------------------------------------------------
# Registry and scopes
# --------------------------------------------------------------------------

def _spec(description: str, properties: dict, required: list, fn) -> dict:
    return {"description": description, "fn": fn,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}


_PAGE = {"type": "integer", "minimum": 1}

TOOL_SPECS = {
    "search_doc": _spec(
        "Keyword search over the documents. Returns typed passages with source, page and section.",
        {"query": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
         "source": {"type": "string"}, "page_min": _PAGE, "page_max": _PAGE},
        ["query"], search_doc),
    "read_page": _spec(
        "Read one full page of a document.",
        {"source": {"type": "string"}, "page": _PAGE}, ["source", "page"], read_page),
    "list_documents": _spec("List the documents and their page counts.", {}, [], list_documents),
    "extract_entities": _spec(
        "Extract dates, numbers, acronyms, definitions and key terms, each with its page reference.",
        {"source": {"type": "string"}, "page_min": _PAGE, "page_max": _PAGE,
         "kinds": {"type": "array", "items": {"type": "string", "enum": list(schemas.ENTITY_TYPES)}}, "top_k": {"type": "integer", "minimum": 1, "maximum": 80}},
        [], extract_entities),
    "generate_quiz_json": _spec(
        "Create a verified multiple-choice quiz in strict JSON from the documents.",
        {"topic": {"type": "string"}, "num_questions": {"type": "integer", "minimum": 1, "maximum": 10},
         "difficulty": {"type": "string", "enum": ["easy", "medium", "hard", "mixed"]}, "source": {"type": "string"}},
        ["topic"], generate_quiz_json),
    "grade_attempt": _spec(
        "Grade a user's quiz answers.",
        {"quiz": {"type": "object"}, "answers": {"type": "array"}}, ["quiz", "answers"], grade_attempt),
}

SCOPES = {
    "research": ["search_doc", "read_page", "list_documents", "extract_entities"],
    "quiz": ["search_doc", "generate_quiz_json"],
    "summarize": ["search_doc", "read_page"],
    "entities": ["extract_entities"],
    "ui": ["grade_attempt"],
}


def openai_tools(scope: str) -> list[dict]:
    """Function-calling schemas for the tools a scope allows."""
    return [{"type": "function", "function": {"name": n, "description": TOOL_SPECS[n]["description"],
                                              "parameters": TOOL_SPECS[n]["parameters"]}}
            for n in SCOPES[scope]]


def call_tool(ctx: ToolContext, name: str, args: dict) -> dict:
    """Run a tool if the step's scope allows it and the arguments are valid. Always traced."""
    started = time.perf_counter()
    entry = {"tool": name, "args": args, "seconds": 0.0, "summary": "", "n_chunks": 0, "error": None}
    ctx.tool_calls.append(entry)
    try:
        if name not in TOOL_SPECS:
            raise ToolError(f"Unknown tool '{name}'.")
        if name not in ctx.allowed:
            raise ToolError(f"The tool '{name}' is not available in this step.")
        problems = validate_args(TOOL_SPECS[name]["parameters"], args)
        if problems:
            raise ToolError("Invalid arguments: " + "; ".join(problems))
        before = len(ctx.chunks)
        result = TOOL_SPECS[name]["fn"](ctx, **args)
        entry["n_chunks"] = len(ctx.chunks) - before
        entry["summary"] = _summarize_call(name, args, result)
        return result
    except ToolError as e:
        entry["error"] = str(e)
        entry["summary"] = f"{name} failed: {e}"[:160]
        raise
    finally:
        entry["seconds"] = round(time.perf_counter() - started, 2)


def _summarize_call(name: str, args: dict, result: dict) -> str:
    if name == "search_doc":
        return f'Searched for "{args.get("query", "")}": {len(result["results"])} passages'
    if name == "read_page":
        return f'Read {args["source"]} page {args["page"]}'
    if name == "list_documents":
        return f'Listed {len(result["documents"])} document(s)'
    if name == "extract_entities":
        return f'Extracted {len(result["entities"])} entities from {result["searched_chunks"]} passages'
    if name == "generate_quiz_json":
        return f'Generated a {len(result["quiz"]["questions"])}-question quiz on "{args.get("topic", "")}"'
    return name


def to_model_text(name: str, result: dict) -> str:
    """How a tool result is shown to a model: passages wrapped as untrusted data, the rest as compact JSON."""
    if name == "search_doc":
        if not result["results"]:
            return "No matching passages. Try different keywords or synonyms."
        return "\n\n".join(guardrails.wrap_passage(r, r["text"]) for r in result["results"])
    if name == "read_page":
        return guardrails.wrap_passage(result, result["text"])
    if name == "generate_quiz_json":
        return (f"Quiz '{result['quiz']['title']}' with {len(result['quiz']['questions'])} questions "
                "is now shown to the user as an interactive quiz. Do not repeat the questions or answers.")
    return json.dumps(result)[:5000]
