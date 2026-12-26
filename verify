"""
Verification pass: every factual claim and every quiz answer is checked against the document.

For each claim the verifier looks at the page it cites. If the page backs the claim, the citation is
kept (and given a section). If it does not, the verifier searches the whole document for a page that
does, and corrects the citation. A claim with no citation gets one if a page supports it. A claim that
nothing supports is marked "Not found in document." and its citation is removed.

Support is measured by how much of the claim's wording appears on the page, with a strict rule for
numbers: every number in a claim must appear on the page. Borderline cases can go to a model judge in
one batched call; without a judge they are treated as unsupported.
"""

import re

import guardrails
import rag_agent as ra

SUPPORT_OK = 0.6        # at or above: supported
SUPPORT_BORDER = 0.35   # between this and OK: borderline, goes to the judge if there is one
MAX_JUDGED = 10
NOT_FOUND = guardrails.NOT_FOUND

_ITEM = r"[\w\-.]+\.(?:pdf|txt|md)\s*,\s*pp?\.?\s*\d+(?:\s*,\s*\u00a7[^()\];]+)?"
CITE_ITEM = re.compile(r"([\w\-.]+\.(?:pdf|txt|md))\s*,\s*pp?\.?\s*(\d+)(?:\s*,\s*\u00a7\s*([^()\];]+))?", re.I)
CITE_PAREN = re.compile(rf"\(\s*{_ITEM}(?:\s*;\s*{_ITEM})*\s*\)", re.I)
MIN_WORDS_BULLET = 3      # a bullet with at least this many content words is treated as a claim
MIN_WORDS_SENTENCE = 5    # a plain sentence needs more words before it counts as a claim
_IMPERATIVES = {"review", "study", "practice", "practise", "read", "revise", "complete", "take", "spend",
                "focus", "attempt", "write", "make", "create", "repeat", "try", "use", "check", "summarize",
                "summarise", "memorize", "memorise", "revisit", "go", "do", "start", "finish"}
_LABEL_NUMBERS = re.compile(r"\b(?:day|step|week|part|question|q|task|session|round|section|chapter)\s*\d+\b", re.I)


# --------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------

def page_text(source: str, page: int) -> str:
    return " ".join(c["text"] for c in ra.index.chunks if c["source"] == source and c["page"] == page)


def section_of(source: str, page: int) -> str | None:
    for c in ra.index.chunks:
        if c["source"] == source and c["page"] == page and c.get("section"):
            return c["section"]
    return None


def numbers_in(text: str) -> set[str]:
    text = _LABEL_NUMBERS.sub("", text)
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def claim_support(claim: str, evidence: str) -> float:
    """0..1: how much of the claim's wording is on the page. Unsupported numbers cap the score."""
    words = set(ra.tokenize(claim))
    if not words:
        return 1.0
    known = set(ra.tokenize(evidence))
    score = len(words & known) / len(words)
    claim_numbers = numbers_in(claim)
    if claim_numbers and not claim_numbers <= numbers_in(evidence):
        score = min(score, 0.25)
    return round(score, 3)


def best_evidence(claim: str, k: int = 6) -> dict | None:
    """The page in the whole document that best supports a claim."""
    best = None
    seen = set()
    for _, chunk in ra.index.search_scored(claim, k=k):
        key = (chunk["source"], chunk["page"])
        if key in seen:
            continue
        seen.add(key)
        evidence = page_text(*key)
        support = claim_support(claim, evidence)
        if best is None or support > best["support"]:
            best = {"source": key[0], "page": key[1], "section": section_of(*key),
                    "support": support, "evidence": evidence}
    return best


def fmt_cite(source: str, page: int, section: str | None = None) -> str:
    return f"({source}, p.{page}, \u00a7{section.strip()})" if section else f"({source}, p.{page})"


# --------------------------------------------------------------------------
# Report verification
# --------------------------------------------------------------------------

def _with_citation(text: str, cite: str) -> str:
    text = text.rstrip()
    end = text[-1] if text and text[-1] in ".!?" else ""
    core = text[:-1] if end else text
    return f"{core.rstrip()} {cite}{end or '.'}"


def verify_report(report: str, judge=None) -> dict:
    """Check every claim in a Markdown report. Returns
    {"report": corrected text, "claims": [...], "stats": {...}}.

    judge(items) -> {id: bool} may be supplied for borderline claims;
    items are [{"id", "claim", "evidence"}]."""
    layout = []   # one entry per line: ("raw", text) or ("claims", prefix, [claim ids or str])
    claims = []
    skip = False

    for line in report.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            skip = bool(re.search(r"gap|not found|limitation|unable|data quality", stripped, re.I))
            layout.append(("raw", line))
            continue
        if not stripped or skip or stripped.startswith("|") or re.fullmatch(r"[-|:\s*_`=>]+", stripped):
            layout.append(("raw", line))
            continue

        m = re.match(r"^(\s*(?:[-*+]|\d+[.)])\s+)?(.*)$", line)
        prefix, body = (m.group(1) or ""), m.group(2)
        parts = []
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            bare = CITE_PAREN.sub("", sentence)
            bare = CITE_ITEM.sub("", bare)
            bare = re.sub(r"\(\s*\)", "", bare).strip()
            bare = re.sub(r"\s+([.,;:!?])", r"\1", bare)
            first = (re.findall(r"[A-Za-z]+", bare) or [""])[0].lower()
            minimum = MIN_WORDS_BULLET if prefix else MIN_WORDS_SENTENCE
            # study instructions ("Review SQL joins") are directions, not claims about the document
            if len(ra.tokenize(bare)) < minimum or first in _IMPERATIVES or NOT_FOUND.lower() in sentence.lower():
                parts.append(sentence)
                continue
            claim = _evaluate(bare, [(f, int(p), (s or "").strip() or None) for f, p, s in CITE_ITEM.findall(sentence)])
            claim["id"] = len(claims) + 1
            claims.append(claim)
            parts.append(claim["id"])
        layout.append(("claims", prefix, parts))

    # One batched judge call for the borderline claims
    stats_judged = 0
    border = [c for c in claims if c["status"] == "borderline"][:MAX_JUDGED]
    verdicts = {}
    if border and judge is not None:
        try:
            verdicts = judge([{"id": c["id"], "claim": c["claim"], "evidence": c["evidence"][:700]} for c in border])
        except Exception:
            verdicts = {}
        stats_judged = len(border)
    for c in claims:
        if c["status"] == "borderline":
            if verdicts.get(c["id"]) is True:
                c["status"] = "corrected" if c["cited"] and c["candidate"][:2] != c["cited"] else "supported"
                c["citation"] = c["candidate"]
            else:
                c["status"] = "unsupported"

    by_id = {c["id"]: c for c in claims}
    lines = []
    for entry in layout:
        if entry[0] == "raw":
            lines.append(entry[1])
            continue
        _, prefix, parts = entry
        rendered = []
        for part in parts:
            if isinstance(part, str):
                rendered.append(part)
                continue
            c = by_id[part]
            if c["status"] == "unsupported":
                rendered.append(f"{c['claim'].rstrip()} **{NOT_FOUND}**")
            else:
                f, p, sec = c["citation"]
                rendered.append(_with_citation(c["claim"], fmt_cite(f, p, sec or section_of(f, p))))
        lines.append(prefix + " ".join(rendered))

    counts = {k: sum(1 for c in claims if c["status"] == k) for k in ("supported", "corrected", "auto_cited", "unsupported")}
    stats = {"total": len(claims), **counts, "judged": stats_judged}
    slim = [{"claim": c["claim"][:200], "status": c["status"], "support": c["support"],
             "citation": (f"{c['citation'][0]} p.{c['citation'][1]}" if c["citation"] else None)} for c in claims]
    return {"report": "\n".join(lines), "claims": slim, "stats": stats}


def _evaluate(bare: str, cites: list) -> dict:
    """Decide the fate of one claim. status: supported | corrected | auto_cited | borderline | unsupported."""
    result = {"claim": bare, "cited": cites[0][:2] if cites else None, "citation": None,
              "candidate": None, "status": "unsupported", "support": 0.0, "evidence": ""}

    best = None
    for f, p, sec in cites:
        evidence = page_text(f, p)
        if evidence:
            support = claim_support(bare, evidence)
            if best is None or support > best[0]:
                best = (support, f, p, sec, evidence)
    if best and best[0] >= SUPPORT_OK:
        result.update(status="supported", support=best[0], citation=(best[1], best[2], best[3]))
        return result

    hit = best_evidence(bare)
    top = max([x for x in (best[0] if best else 0.0, hit["support"] if hit else 0.0)])
    if hit and hit["support"] >= SUPPORT_OK:
        result.update(status="corrected" if cites else "auto_cited", support=hit["support"],
                      citation=(hit["source"], hit["page"], hit["section"]))
    elif top >= SUPPORT_BORDER:
        use = hit if hit and hit["support"] >= (best[0] if best else 0.0) else None
        if use:
            result.update(candidate=(use["source"], use["page"], use["section"]), evidence=use["evidence"])
        else:
            result.update(candidate=(best[1], best[2], best[3]), evidence=best[4])
        result.update(status="borderline", support=top)
    else:
        result.update(support=top)
    return result


# --------------------------------------------------------------------------
# Quiz verification
# --------------------------------------------------------------------------

def verify_quiz(quiz: dict) -> dict:
    """Check each question's answer key against its page_ref. Unsupported questions are marked
    verified=False with the explanation "Not found in document." and are excluded from grading.
    A wrong page_ref is corrected when another page supports the answer. Safe to run twice."""
    out = {"title": quiz["title"], "questions": []}
    verified = relocated = 0
    for q in quiz["questions"]:
        q = dict(q)
        ref = dict(q.get("page_ref") or {})
        correct = q["options"][q["answer"]]
        claim = f"{q['question']} {correct}. {q.get('explanation', '')}"
        evidence = page_text(ref.get("source", ""), int(ref.get("page", 0) or 0))
        support = claim_support(claim, evidence) if evidence else 0.0

        if support < SUPPORT_OK:
            hit = best_evidence(claim)
            if hit and hit["support"] >= SUPPORT_OK:
                ref = {"source": hit["source"], "page": hit["page"], "section": hit["section"]}
                support = hit["support"]
                relocated += 1

        q["support"] = support
        if support >= SUPPORT_OK:
            q["verified"] = True
            claimed = ref.get("section")  # keep a model-supplied section only if it really is on that page
            if claimed and claimed.lower() not in page_text(ref["source"], ref["page"]).lower():
                claimed = None
            ref["section"] = claimed or section_of(ref["source"], ref["page"])
            verified += 1
        else:
            q["verified"] = False
            q["explanation"] = NOT_FOUND
        q["page_ref"] = ref
        q["source"], q["page"] = ref.get("source", ""), ref.get("page", 0)
        out["questions"].append(q)
    out["verification"] = {"verified": verified, "unverified": len(out["questions"]) - verified,
                           "relocated": relocated}
    return out
