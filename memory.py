"""
Agent memory, deliberately small.

Stored: preferences, a moving-average mastery score per topic, and a few short facts the user
stated. Not stored: question text, answers, document text, goals, or anything copied from a
document. That keeps the file tiny, keeps private content out of it, and stops a poisoned
document from planting instructions in the agent's long-term memory.
"""

import datetime
import json
from pathlib import Path

import guardrails

MEMORY_FILE = Path("memory.json")
VERSION = 2
ALPHA = 0.4  # weight of the newest quiz when updating a topic's mastery
MAX_TOPICS = 60
MAX_FACTS = 20

PREF_DEFAULTS = {"quiz_length": 5, "difficulty": "mixed"}
PREF_ALLOWED = {
    "quiz_length": (3, 5, 8, 10),
    "difficulty": ("easy", "medium", "hard", "mixed", "adaptive"),
}


def _empty() -> dict:
    return {"version": VERSION, "preferences": dict(PREF_DEFAULTS), "mastery": {}, "facts": []}


def load() -> dict:
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return _empty()
    memory = _empty()
    # Version 1 kept raw quiz questions. They are intentionally not carried over; short notes become facts.
    memory["facts"] = [str(f)[:200] for f in (data.get("facts") or data.get("notes") or [])][-MAX_FACTS:]
    for key, value in (data.get("preferences") or {}).items():
        if key in PREF_ALLOWED and value in PREF_ALLOWED[key]:
            memory["preferences"][key] = value
    for topic, m in (data.get("mastery") or {}).items():
        try:
            memory["mastery"][str(topic)[:80]] = {
                "score": min(1.0, max(0.0, float(m["score"]))),
                "attempts": int(m["attempts"]),
                "last": str(m.get("last", "")),
            }
        except Exception:
            continue
    return memory


def save(memory: dict) -> None:
    MEMORY_FILE.write_text(json.dumps(memory), encoding="utf-8")


def add_fact(text: str) -> bool:
    """Store a short statement from the user. Refuses text that looks like an instruction to an AI."""
    text = " ".join(str(text).split())[:200]
    if not text or guardrails.find_injection(text):
        return False
    memory = load()
    if text not in memory["facts"]:
        memory["facts"] = (memory["facts"] + [text])[-MAX_FACTS:]
        save(memory)
    return True


def set_preference(key: str, value) -> bool:
    if key not in PREF_ALLOWED or value not in PREF_ALLOWED[key]:
        return False
    memory = load()
    memory["preferences"][key] = value
    save(memory)
    return True


def get_preferences() -> dict:
    return load()["preferences"]


def update_mastery(by_topic: dict) -> None:
    """by_topic: {topic: {"correct": int, "total": int}} from one graded quiz."""
    memory = load()
    today = datetime.date.today().isoformat()
    for topic, result in by_topic.items():
        total = int(result.get("total", 0))
        if total <= 0:
            continue
        observed = int(result.get("correct", 0)) / total
        topic = str(topic)[:80]
        old = memory["mastery"].get(topic)
        score = observed if old is None else (1 - ALPHA) * old["score"] + ALPHA * observed
        memory["mastery"][topic] = {
            "score": round(score, 3),
            "attempts": (old["attempts"] if old else 0) + 1,
            "last": today,
        }
    if len(memory["mastery"]) > MAX_TOPICS:  # keep the weakest and most recent topics
        ranked = sorted(memory["mastery"].items(), key=lambda kv: (kv[1]["score"], kv[1]["last"]))
        memory["mastery"] = dict(ranked[:MAX_TOPICS])
    save(memory)


def weak_topics(k: int = 5, below: float = 0.7) -> list[str]:
    mastery = load()["mastery"]
    weak = sorted((v["score"], t) for t, v in mastery.items() if v["score"] < below)
    return [t for _, t in weak[:k]]


def average_mastery():
    mastery = load()["mastery"]
    if not mastery:
        return None
    return sum(v["score"] for v in mastery.values()) / len(mastery)


def summary() -> str:
    memory = load()
    lines = [
        f"- Preferences: {memory['preferences']['quiz_length']} questions per quiz, "
        f"difficulty {memory['preferences']['difficulty']}"
    ]
    lines += [f"- {fact}" for fact in memory["facts"]]
    weak = weak_topics()
    if weak:
        lines.append("- Weak topics (lowest mastery first): " + "; ".join(weak))
    strong = sorted(((v["score"], t) for t, v in memory["mastery"].items() if v["score"] >= 0.7), reverse=True)[:3]
    if strong:
        lines.append("- Strong topics: " + "; ".join(t for _, t in strong))
    return "\n".join(lines)


def forget_all() -> None:
    if MEMORY_FILE.exists():
        MEMORY_FILE.unlink()
