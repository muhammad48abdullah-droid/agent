"""
Map-reduce summarisation for documents too big for one prompt (built for files up to ~200 MB).

  plan    split the page range into at most MAX_WINDOWS windows
  map     for each window, pick the passages most relevant to the user's focus (so a window never
          exceeds WINDOW_CHARS), and have the model summarise them with page and section citations
  reduce  merge the partial summaries, a few at a time, until one summary is left

Nothing here loads the whole document into a prompt, and the number of model calls is bounded by
MAX_WINDOWS plus a few reduce calls, whatever the file size. It is a generator: it yields progress
events as it goes and returns the result, so the UI can show a live progress bar.
"""

import math
import os

import guardrails
import llm
import rag_agent as ra

WINDOW_PAGES = 8                                           # pages per window for small documents
MAX_WINDOWS = int(os.environ.get("MAPREDUCE_MAX_WINDOWS", "10"))
WINDOW_CHARS = 6000                                        # passage text sent per map call
REDUCE_FANIN = 5                                           # partial summaries merged per reduce call

MAPPER_SYSTEM = """ROLE: mapper
You summarise passages from a document for a study goal. """ + guardrails.UNTRUSTED_NOTICE + """
Write 3 to 6 bullets. End every bullet with a citation copied from the tag of the passage it came from, in the form (file.pdf, p.4, \u00a7Section title); leave out the section part if the tag's section is empty. Use only what the passages say. If they contain nothing relevant to the goal, reply with exactly: Not found in document."""

REDUCER_SYSTEM = """ROLE: reducer
You merge partial summaries of one document into a single summary. Keep every citation attached to its claim, remove duplicates, group related points under short headings if that helps, and do not add facts that are not in the partial summaries. Output Markdown bullets."""


def plan_windows(source: str) -> list[tuple[int, int]]:
    pages = ra.index.pages_of(source)
    if not pages:
        return []
    size = max(WINDOW_PAGES, math.ceil(len(pages) / MAX_WINDOWS))
    return [(pages[i], pages[min(i + size, len(pages)) - 1]) for i in range(0, len(pages), size)]


def window_material(source: str, first: int, last: int, focus: str) -> list[dict]:
    """The chunks of one window to send to the model, most relevant first, within WINDOW_CHARS."""
    in_window = [c for c in ra.index.chunks if c["source"] == source and first <= c["page"] <= last]
    if sum(len(c["text"]) for c in in_window) <= WINDOW_CHARS:
        return in_window
    ranked = [c for _, c in ra.index.search_scored(focus, k=60, source=source, page_min=first, page_max=last)]
    chosen, used = [], 0
    for c in ranked + [c for c in in_window if c not in ranked]:   # relevant ones first, then in page order
        if used + len(c["text"]) > WINDOW_CHARS:
            continue
        chosen.append(c)
        used += len(c["text"])
    order = {c["id"]: i for i, c in enumerate(in_window)}
    return sorted(chosen, key=lambda c: order[c["id"]])


def summarize_iter(source: str, focus: str, goal: str = ""):
    """Generator: yields ("progress", {...}) events and returns
    {"text", "chunks", "windows", "pages"}. Raises RuntimeError when the file has no extractable text."""
    windows = plan_windows(source)
    if not windows:
        raise RuntimeError(f"{source} has no extractable text. If it is a scanned PDF, enable OCR (see the README).")
    total_pages = len(ra.index.pages_of(source))
    used: dict[str, dict] = {}
    partials: list[str] = []

    for i, (first, last) in enumerate(windows, 1):
        yield ("progress", {"stage": "map", "done": i - 1, "total": len(windows),
                            "label": f"pages {first} to {last}"})
        chunks = window_material(source, first, last, focus)
        for c in chunks:
            used.setdefault(c["id"], {"id": c["id"], "source": c["source"], "page": c["page"],
                                      "section": c.get("section"), "score": 0.0, "text": c["text"], "flagged": False})
        passages = "\n\n".join(guardrails.wrap_passage(c, guardrails.sanitize_passage(c["text"])[0]) for c in chunks)
        reply = llm.call(
            [{"role": "system", "content": MAPPER_SYSTEM},
             {"role": "user", "content": f"Study goal: {goal or focus}\nFocus: {focus}\n\nPassages:\n{passages}"}],
            max_tokens=700, label=f"map {first}-{last}")
        text = (reply.content or "").strip()
        if text and "not found in document" not in text.lower()[:40]:
            partials.append(text)

    if not partials:
        return {"text": guardrails.NOT_FOUND, "chunks": list(used.values()), "windows": len(windows), "pages": total_pages}

    rounds = 0
    while len(partials) > 1:
        rounds += 1
        groups = [partials[i:i + REDUCE_FANIN] for i in range(0, len(partials), REDUCE_FANIN)]
        merged = []
        for j, group in enumerate(groups, 1):
            yield ("progress", {"stage": "reduce", "done": j - 1, "total": len(groups),
                                "label": f"merging summaries, round {rounds}"})
            reply = llm.call(
                [{"role": "system", "content": REDUCER_SYSTEM},
                 {"role": "user", "content": f"Study goal: {goal or focus}\n\nPartial summaries:\n\n" + "\n\n---\n\n".join(group)}],
                max_tokens=900, label=f"reduce round {rounds}")
            merged.append((reply.content or "").strip())
        partials = [m for m in merged if m]

    yield ("progress", {"stage": "reduce", "done": 1, "total": 1, "label": "finished"})
    return {"text": partials[0] if partials else guardrails.NOT_FOUND, "chunks": list(used.values()),
            "windows": len(windows), "pages": total_pages}
