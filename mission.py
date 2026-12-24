"""
Mission mode: give the agent a goal and it works on its own.

    plan -> for each task: run a focused tool loop -> verify the result against the pages it read
         -> retry with feedback, or re-plan if the task failed
         -> write the report -> review it -> fill any gaps -> save it and remember the outcome

The agent decides the steps, checks its own work, and recovers from failure without
the user sending another message. Everything it does is reported as events, so the
interface can show live progress.
"""

import json
import re
import time

import rag_agent as ra

MAX_TASKS = 5          # tasks in a plan
MAX_TASK_STEPS = 6     # tool calls allowed per task
MAX_RETRIES = 1        # times a task is re-run after failing verification
CALL_BUDGET = 40       # model calls allowed per mission (keeps free tiers usable)

EXECUTOR_TOOLS = {
    "search_documents", "read_page", "list_documents", "calculator",
    "wikipedia_lookup", "recall_memory", "create_quiz",
}

PLANNER_SYSTEM = """ROLE: planner
You are the planning module of a study and research agent. Break the user's goal into 2 to 5 concrete tasks that can be done with the user's documents. Each task must be doable on its own with search and page-reading tools and must hand back something specific (findings, a summary, a quiz). If the goal involves a quiz or practice questions, make that the last task. Use what you know about the user (memory) to focus on their weak spots.
Reply with JSON only, no other text:
{"tasks": [{"title": "short title", "instruction": "what to do and what to hand back"}]}"""

EXECUTOR_SYSTEM = """ROLE: executor
You are the execution module of a study and research agent. Complete the task you are given using your tools: search the documents, read pages in full when snippets are not enough, and cite every document fact like (file.pdf, p.4) using exact file names and page numbers your tools returned.
Report your findings in under 250 words. If the task asks for a quiz, read the relevant pages, call create_quiz, then reply with one sentence. Never invent facts. If the documents do not contain something, say so plainly."""

WRITER_SYSTEM = """ROLE: writer
You are the writing module of a study and research agent. Write the final deliverable in Markdown for the user's goal, using ONLY the findings provided. Keep each (file, page) citation next to the claim it supports. Do not add facts that are not in the findings. Use headings and lists. If some part of the goal could not be completed, say so under a "Gaps" heading."""

REVIEWER_SYSTEM = """ROLE: reviewer
You are a strict reviewer. Decide whether the report fully achieves the user's goal. List concrete missing pieces only; do not nitpick style.
Reply with JSON only: {"complete": true or false, "gaps": ["missing piece", ...]}"""

REPLAN_SYSTEM = """ROLE: replanner
A task in the plan failed. Given the goal, what is already done, the failed task and the tasks still to do, write the remaining tasks again so the goal can still be reached. Use 1 to 4 tasks. Try a different approach for the failed part.
Reply with JSON only: {"tasks": [{"title": "short title", "instruction": "what to do and hand back"}]}"""

stats = {"calls": 0}


# --------------------------------------------------------------------------
# Model access
# --------------------------------------------------------------------------

def llm(messages: list, tools: list | None = None, max_tokens: int = 1800):
    """One model call. Waits and retries when the provider's free-tier rate limit is hit."""
    delay = 6
    for attempt in range(4):
        try:
            kwargs = {"model": ra.MODEL, "messages": messages, "max_tokens": max_tokens}
            if tools:
                kwargs["tools"] = tools
            stats["calls"] += 1
            return ra.client.chat.completions.create(**kwargs).choices[0].message
        except Exception as e:
            if "429" in str(e) and attempt < 3:
                time.sleep(delay)
                delay *= 2
                continue
            raise


def parse_json(text: str | None):
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def ask_json(system: str, user: str):
    msg = llm([{"role": "system", "content": system}, {"role": "user", "content": user}])
    return parse_json(msg.content)


def short(text: str, limit: int = 1500) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------

def clean_tasks(data) -> list[dict]:
    tasks = []
    if isinstance(data, dict) and isinstance(data.get("tasks"), list):
        for t in data["tasks"][:MAX_TASKS]:
            if isinstance(t, dict) and t.get("title") and t.get("instruction"):
                tasks.append({"title": str(t["title"])[:80], "instruction": str(t["instruction"])[:500]})
    return tasks


def plan_tasks(goal: str) -> list[dict]:
    user = (
        f"Goal: {goal}\n\nDocuments available:\n{ra.list_documents()}\n\n"
        f"What you remember about the user:\n{ra.recall_memory()}"
    )
    return clean_tasks(ask_json(PLANNER_SYSTEM, user)) or [{"title": "Complete the goal", "instruction": goal}]


def replan(goal: str, records: list, failed: dict, remaining: list) -> list[dict]:
    done = "\n".join(f"- {r['title']}: {short(r['text'], 200)}" for r in records if r["status"] in ("done", "warn"))
    user = (
        f"Goal: {goal}\n\nAlready done:\n{done or 'nothing yet'}\n\n"
        f"Failed task: {failed['title']}\n\n"
        f"Tasks still to do: {', '.join(t['title'] for t in remaining) or 'none'}"
    )
    return clean_tasks(ask_json(REPLAN_SYSTEM, user)) or remaining


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------

def run_task(goal: str, task: dict, findings: str, feedback: str | None = None) -> dict:
    """Run one task with its own tool loop and a fresh, small context."""
    user = f"Overall goal: {goal}\n\nYour task: {task['title']}\n{task['instruction']}\n"
    if findings:
        user += f"\nFindings from earlier tasks:\n{findings}\n"
    if feedback:
        user += f"\nYour previous attempt was rejected for these reasons. Fix them:\n{feedback}\n"

    tools = [t for t in ra.TOOLS if t["function"]["name"] in EXECUTOR_TOOLS]
    ra.last_hits.clear()
    ra.last_steps.clear()
    messages = [{"role": "system", "content": EXECUTOR_SYSTEM}, {"role": "user", "content": user}]

    text = ""
    for _ in range(MAX_TASK_STEPS):
        msg = llm(messages, tools)
        entry = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls
            ]
        messages.append(entry)
        if not msg.tool_calls:
            text = msg.content or ""
            break
        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except Exception:
                args = {}
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": ra.run_tool(call.function.name, args)}
            )
    else:  # out of steps: make it write up what it has
        messages.append({"role": "user", "content": "Stop using tools. Write up what you found so far."})
        text = llm(messages).content or ""

    return {"text": text, "sources": list(ra.last_hits), "steps": list(ra.last_steps)}


def has_quiz(result: dict) -> bool:
    return any("quiz" in s for s in result["steps"])


def verify(result: dict) -> list[str]:
    """Check the result against the pages the agent actually read. No model call needed."""
    text = result["text"].strip()
    issues = []
    if not text and not has_quiz(result):
        return ["The task produced no output."]
    if not result["sources"]:
        issues.append("No document passages were read, so nothing is grounded in the documents.")
    if text and result["sources"] and not has_quiz(result) and not ra.CITE_RE.search(text):
        issues.append("The findings contain no (file, page) citations.")
    for w in ra.grounding_report(text, result["sources"])[:3]:
        issues.append(f'Not supported by the pages read: "{w["claim"]}" ({w["cite"]}). {w["reason"]}')
    return issues


# --------------------------------------------------------------------------
# Writing and review
# --------------------------------------------------------------------------

def write_report(goal: str, records: list) -> str:
    findings = "\n\n".join(f"## {r['title']}\n{r['text']}" for r in records if r["text"].strip())
    user = f"Goal: {goal}\n\nFindings:\n{findings}"
    return llm([{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": user}],
               max_tokens=2200).content or ""


def review_report(goal: str, report: str) -> dict:
    data = ask_json(REVIEWER_SYSTEM, f"Goal: {goal}\n\nReport:\n{short(report, 4000)}")
    if isinstance(data, dict) and isinstance(data.get("gaps"), list):
        gaps = [str(g) for g in data["gaps"]][:4]
        return {"complete": bool(data.get("complete", not gaps)) and not gaps, "gaps": gaps}
    return {"complete": True, "gaps": []}


# --------------------------------------------------------------------------
# The mission loop
# --------------------------------------------------------------------------

def record_of(task: dict, result: dict, status: str, issues: list, attempts: int) -> dict:
    return {
        "title": task["title"], "status": status, "issues": issues, "attempts": attempts,
        "text": result["text"], "sources": result["sources"], "steps": result["steps"],
        "quizzes": [s["quiz"] for s in result["steps"] if "quiz" in s],
    }


def run_mission(goal: str):
    """Generator of events:
        ("stage", text)                 what the agent is doing now
        ("plan", tasks)                 the task list
        ("task", i, status, detail)     status: running, retrying, done, warn, failed
        ("replan", start, new_tasks)    remaining tasks were rewritten, starting at index `start`
        ("done", result)                the finished mission
    """
    started = time.perf_counter()
    stats["calls"] = 0

    yield ("stage", "Planning")
    tasks = plan_tasks(goal)
    yield ("plan", tasks)

    records: list[dict] = []
    findings = ""
    replans = 0
    i = 0
    while i < len(tasks):
        task = tasks[i]
        feedback, result, issues, status, attempts = None, {"text": "", "sources": [], "steps": []}, [], "failed", 0

        for attempt in range(MAX_RETRIES + 1):
            attempts = attempt + 1
            yield ("task", i, "running" if attempt == 0 else "retrying", "; ".join(issues))
            try:
                result = run_task(goal, task, findings, feedback)
            except Exception as e:
                if any(code in str(e) for code in ("401", "403", "404", "429")):
                    raise  # key, model or rate limit: nothing a retry can fix
                result, issues = {"text": "", "sources": [], "steps": []}, [f"The task crashed: {e}"]
                break
            issues = verify(result)
            if not issues:
                status = "done"
                break
            if attempt < MAX_RETRIES and stats["calls"] < CALL_BUDGET:
                feedback = "\n".join(f"- {x}" for x in issues)
                continue
            status = "warn" if (result["text"].strip() or has_quiz(result)) else "failed"

        records.append(record_of(task, result, status, issues, attempts))
        yield ("task", i, status, "; ".join(issues))

        if status != "failed":
            findings += f"\n\n### {task['title']}\n{short(result['text'])}"
        elif replans < 1 and stats["calls"] < CALL_BUDGET:
            replans += 1
            yield ("stage", "Re-planning after a failed task")
            new_remaining = replan(goal, records, task, tasks[i + 1:])
            tasks = tasks[: i + 1] + new_remaining
            yield ("replan", i + 1, new_remaining)
        i += 1

    usable = [r for r in records if r["status"] in ("done", "warn")]
    if not usable:
        raise RuntimeError("None of the tasks produced usable results. Try a more specific goal.")

    yield ("stage", "Writing the report")
    report = write_report(goal, usable)

    yield ("stage", "Reviewing the report")
    review = review_report(goal, report)
    revised = False
    if not review["complete"] and review["gaps"] and stats["calls"] < CALL_BUDGET:
        yield ("stage", "Filling the gaps the review found")
        gap_task = {"title": "Fill the gaps", "instruction": "Find the missing information: " + "; ".join(review["gaps"])}
        try:
            result = run_task(goal, gap_task, findings)
            issues = verify(result)
            if result["text"].strip():
                records.append(record_of(gap_task, result, "done" if not issues else "warn", issues, 1))
                report = write_report(goal, [r for r in records if r["status"] in ("done", "warn")])
                revised = True
        except Exception as e:
            if any(code in str(e) for code in ("401", "403", "404", "429")):
                raise

    all_sources: list[dict] = []
    for r in records:
        for h in r["sources"]:
            if h not in all_sources:
                all_sources.append(h)

    title = f"Mission {goal[:40]}"
    ra.save_note(title, report)
    ra.remember(f"Completed a mission: {goal[:120]}")

    yield ("done", {
        "goal": goal,
        "report": report,
        "tasks": records,
        "review": {**review, "revised": revised},
        "quizzes": [q for r in records for q in r["quizzes"]],
        "sources": all_sources,
        "weak_claims": ra.grounding_report(report, all_sources)[:5],
        "model_calls": stats["calls"],
        "seconds": round(time.perf_counter() - started, 1),
        "note_title": title,
    })
