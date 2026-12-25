"""
Typed schemas and strict validators shared by the tools, the verifier, memory and the UI.

Everything the agent hands to the UI is JSON that passes these checks. Model output is first
coerced (forgiving: "B" becomes 1, "Medium" becomes "medium"), then validated strictly. Anything
that still fails is reported back to the model for one repair attempt.
"""

from __future__ import annotations

from typing import Optional, TypedDict

DIFFICULTIES = ("easy", "medium", "hard")
STEP_KINDS = ("summarize", "entities", "quiz", "research")
ENTITY_TYPES = ("date", "number", "acronym", "definition", "term")


# --------------------------------------------------------------------------
# Types (documentation as much as type hints)
# --------------------------------------------------------------------------

class PageRef(TypedDict):
    source: str            # exact file name, e.g. "Junior_Data_Analyst.pdf"
    page: int              # 1-based page number
    section: Optional[str]  # nearest heading above the passage, when one could be detected


class QuizQuestion(TypedDict, total=False):
    id: str                # "q1", "q2", ...
    question: str
    options: list          # 2 to 5 distinct strings (4 by default)
    answer: int            # 0-based index into options
    explanation: str       # one sentence of evidence
    difficulty: str        # "easy" | "medium" | "hard"
    page_ref: PageRef
    topic: str             # optional; used for mastery tracking, defaults to the section or page
    verified: bool         # set by the verifier
    support: float         # 0..1 evidence overlap, set by the verifier
    source: str            # flat copy of page_ref.source (kept for older UI code)
    page: int              # flat copy of page_ref.page


class Quiz(TypedDict):
    title: str
    questions: list


QUIZ_JSON_SCHEMA = {
    "type": "object",
    "required": ["title", "questions"],
    "additionalProperties": False,
    "properties": {
        "title": {"type": "string"},
        "questions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 10,
            "items": {
                "type": "object",
                "required": ["question", "options", "answer", "explanation", "difficulty", "page_ref"],
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 5},
                    "answer": {"type": "integer", "description": "0-based index of the correct option"},
                    "explanation": {"type": "string"},
                    "difficulty": {"type": "string", "enum": list(DIFFICULTIES)},
                    "page_ref": {
                        "type": "object",
                        "required": ["source", "page"],
                        "properties": {
                            "source": {"type": "string"},
                            "page": {"type": "integer", "minimum": 1},
                            "section": {"type": ["string", "null"]},
                        },
                    },
                    "topic": {"type": "string"},
                },
            },
        },
    },
}

MEMORY_SCHEMA = {
    "version": 2,
    "preferences": {"quiz_length": "int", "difficulty": "easy|medium|hard|mixed|adaptive"},
    "mastery": {"<topic>": {"score": "0..1 moving average", "attempts": "int", "last": "YYYY-MM-DD"}},
    "facts": ["short distilled statements the user told the agent (max 20)"],
}

STEP_TRACE_SCHEMA = {
    "tool_calls": [{"tool": "str", "args": "dict", "seconds": "float", "summary": "str", "n_chunks": "int"}],
    "chunks": [{"id": "str", "source": "str", "page": "int", "section": "str|null", "score": "float", "text": "str"}],
    "citations": [{"source": "str", "page": "int", "section": "str|null"}],
    "llm": {"calls": "int", "prompt_tokens": "int", "completion_tokens": "int", "estimated": "bool", "entries": "list"},
    "seconds": "float",
}


# --------------------------------------------------------------------------
# Coercion (forgiving) and validation (strict)
# --------------------------------------------------------------------------

_DIFFICULTY_ALIASES = {
    "beginner": "easy", "basic": "easy", "simple": "easy", "easy": "easy",
    "intermediate": "medium", "moderate": "medium", "normal": "medium", "medium": "medium",
    "advanced": "hard", "difficult": "hard", "challenging": "hard", "hard": "hard",
}


def make_page_ref(source: str, page: int, section: Optional[str] = None) -> PageRef:
    return {"source": str(source), "page": int(page), "section": (section or None)}


def _answer_index(answer, options: list) -> int:
    """Accept a 0-based number, a letter A-E, or the text of the correct option."""
    if isinstance(answer, bool):
        raise ValueError("answer must not be a boolean")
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


def _strip_label(option: str) -> str:
    """'A) Paris' -> 'Paris'"""
    option = str(option).strip()
    if len(option) > 2 and option[0].upper() in "ABCDE" and option[1] in ").:" and option[2] == " ":
        return option[3:].strip() if option[2] == " " and len(option) > 3 else option
    return option


def coerce_question(raw: dict, index: int = 1) -> dict:
    """Forgiving normalisation of one question into the strict shape (does not validate)."""
    q = dict(raw) if isinstance(raw, dict) else {}
    options = [_strip_label(o) for o in q.get("options", [])] if isinstance(q.get("options"), list) else []
    try:
        answer = _answer_index(q.get("answer"), options)
    except Exception:
        answer = -1

    ref = q.get("page_ref")
    if not isinstance(ref, dict):
        ref = {"source": q.get("source", ""), "page": q.get("page", 0), "section": q.get("section")}
    try:
        page = int(ref.get("page") or 0)
    except Exception:
        page = 0
    section = ref.get("section")
    section = str(section).strip() if section not in (None, "", "null", "None") else None

    difficulty = _DIFFICULTY_ALIASES.get(str(q.get("difficulty", "medium")).strip().lower(), "medium")
    out = {
        "id": str(q.get("id") or f"q{index}"),
        "question": str(q.get("question", "")).strip(),
        "options": options,
        "answer": answer,
        "explanation": str(q.get("explanation", "")).strip(),
        "difficulty": difficulty,
        "page_ref": make_page_ref(str(ref.get("source", "")).strip(), page, section),
    }
    if q.get("topic"):
        out["topic"] = str(q["topic"]).strip()[:80]
    return out


def validate_question(q: dict, allowed: Optional[set] = None) -> list[str]:
    """Strict check of one coerced question. Returns a list of problems (empty means valid)."""
    errors = []
    if not q.get("question"):
        errors.append("question is empty")
    options = q.get("options")
    if not isinstance(options, list) or not 2 <= len(options) <= 5:
        errors.append("options must be a list of 2 to 5 strings")
    else:
        if any(not isinstance(o, str) or not o.strip() for o in options):
            errors.append("options must be non-empty strings")
        if len({o.strip().lower() for o in options}) != len(options):
            errors.append("options must be distinct")
        if not isinstance(q.get("answer"), int) or not 0 <= q["answer"] < len(options):
            errors.append("answer must be the 0-based index of one of the options")
    if q.get("difficulty") not in DIFFICULTIES:
        errors.append("difficulty must be easy, medium or hard")
    ref = q.get("page_ref") or {}
    if not ref.get("source") or not isinstance(ref.get("page"), int) or ref["page"] < 1:
        errors.append("page_ref needs a source and a page number of 1 or more")
    elif allowed is not None and (ref["source"], ref["page"]) not in allowed:
        errors.append(f"page_ref {ref['source']} p.{ref['page']} is not one of the passages provided")
    return errors


def normalize_quiz(data, allowed: Optional[set] = None, max_questions: int = 10) -> tuple[Optional[Quiz], list[str]]:
    """Turn model output into a strict quiz. Returns (quiz or None, problems).
    Valid questions are kept even when others fail, so one bad question never loses the quiz."""
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        return None, ["the JSON must be an object with a 'title' and a 'questions' list"]

    questions, errors = [], []
    for i, raw in enumerate(data["questions"][:max_questions], 1):
        q = coerce_question(raw, i)
        problems = validate_question(q, allowed)
        if problems:
            errors.append(f"question {i}: " + "; ".join(problems))
            continue
        q["id"] = f"q{len(questions) + 1}"
        q["source"], q["page"] = q["page_ref"]["source"], q["page_ref"]["page"]  # flat copies for older UI code
        questions.append(q)
    if not questions:
        return None, errors or ["no questions"]
    return {"title": str(data.get("title") or "Quiz")[:80], "questions": questions}, errors


def topic_of(q: dict) -> str:
    """The topic a question counts towards in mastery tracking."""
    ref = q.get("page_ref") or {}
    return (q.get("topic") or ref.get("section") or f"Page {ref.get('page', '?')}")[:80]
