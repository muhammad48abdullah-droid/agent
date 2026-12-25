"""
One place that calls the model.

- Retries with backoff when a free tier returns a rate-limit error (429).
- Records latency and token usage for every call in LOG, so each mission step can report
  what it cost. If the provider does not return usage, tokens are estimated (about 4 characters
  per token) and marked as estimated.
"""

import json
import time

import rag_agent as ra

LOG: list[dict] = []   # one entry per model call: label, seconds, prompt_tokens, completion_tokens, estimated


def mark() -> int:
    """Position in LOG; pass it to since() later to get the calls made in between."""
    return len(LOG)


def since(position: int) -> list[dict]:
    return LOG[position:]


def totals(entries: list[dict]) -> dict:
    return {
        "calls": len(entries),
        "prompt_tokens": sum(e["prompt_tokens"] for e in entries),
        "completion_tokens": sum(e["completion_tokens"] for e in entries),
        "estimated": any(e["estimated"] for e in entries),
        "entries": entries,
    }


def call(messages: list, tools: list | None = None, max_tokens: int = 1800, label: str = ""):
    """One model call. Returns the response message."""
    delay = 6
    for attempt in range(4):
        started = time.perf_counter()
        try:
            kwargs = {"model": ra.MODEL, "messages": messages, "max_tokens": max_tokens}
            if tools:
                kwargs["tools"] = tools
            response = ra.client.chat.completions.create(**kwargs)
        except Exception as e:
            if "429" in str(e) and attempt < 3:
                time.sleep(delay)
                delay *= 2
                continue
            raise
        message = response.choices[0].message
        usage = getattr(response, "usage", None)
        if usage is not None and getattr(usage, "prompt_tokens", None) is not None:
            prompt_tokens, completion_tokens, estimated = usage.prompt_tokens, usage.completion_tokens, False
        else:
            prompt_tokens = len(json.dumps(messages, default=str)) // 4
            completion_tokens = len((message.content or "")) // 4
            estimated = True
        LOG.append({
            "label": label or "call",
            "seconds": round(time.perf_counter() - started, 2),
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "estimated": estimated,
        })
        return message
    raise RuntimeError("unreachable")
