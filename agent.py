"""
A minimal agentic AI loop built directly on the Anthropic API.

Setup:
    pip install anthropic
    export ANTHROPIC_API_KEY="your-key"
    python agent.py

How it works (the core of every agent):
    1. Send the goal + tool definitions to the model.
    2. If the model asks to use a tool, run it and send the result back.
    3. Repeat until the model answers without requesting a tool.
"""

import ast
import json
import operator
import os
from datetime import datetime

import anthropic

MODEL = "claude-sonnet-5-5"
MAX_STEPS = 10  # safety limit so the agent can't loop forever

client = anthropic.Anthropic()

SYSTEM_PROMPT = (
    "You are a capable assistant agent. Break the user's goal into steps, "
    "use tools when they help, and check results before answering. "
    "If a tool fails, try a different approach. Be concise in the final answer."
)

# --------------------------------------------------------------------------
# 1. TOOLS: plain Python functions the agent can call
# --------------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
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
    """Safely evaluate a math expression (no eval())."""
    return str(_eval(ast.parse(expression, mode="eval").body))


def get_current_time() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_file(path: str) -> str:
    """Read a text file from the current working directory only."""
    full = os.path.abspath(path)
    if not full.startswith(os.getcwd()):
        return "Error: access outside the working directory is not allowed."
    with open(full, "r", encoding="utf-8") as f:
        return f.read()[:5000]


def save_note(filename: str, content: str) -> str:
    """Save text to a file inside ./notes/."""
    os.makedirs("notes", exist_ok=True)
    safe_name = os.path.basename(filename)
    with open(os.path.join("notes", safe_name), "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved notes/{safe_name}"


TOOL_FUNCTIONS = {
    "calculator": calculator,
    "get_current_time": get_current_time,
    "read_file": read_file,
    "save_note": save_note,
}

# Tool schemas tell the model what each tool does and what arguments it takes.
TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate a math expression, e.g. '(12.5 * 4) / 3'.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
    {
        "name": "get_current_time",
        "description": "Get the current local date and time.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_file",
        "description": "Read a text file from the current working directory.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "save_note",
        "description": "Save text content to a file in the notes folder.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["filename", "content"],
        },
    },
]

# --------------------------------------------------------------------------
# 2. THE AGENT LOOP
# --------------------------------------------------------------------------


def run_agent(goal: str, history: list | None = None) -> tuple[str, list]:
    messages = history or []
    messages.append({"role": "user", "content": goal})

    for step in range(1, MAX_STEPS + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        # No tool requested -> the agent is done
        if response.stop_reason != "tool_use":
            text = "".join(b.text for b in response.content if b.type == "text")
            return text, messages

        # Run every tool the model requested and feed results back
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [step {step}] tool: {block.name}({json.dumps(block.input)})")
            try:
                result = TOOL_FUNCTIONS[block.name](**block.input)
                is_error = False
            except Exception as e:  # let the agent see errors and recover
                result, is_error = f"Error: {e}", True
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result),
                    "is_error": is_error,
                }
            )
        messages.append({"role": "user", "content": tool_results})

    return "Stopped: reached the maximum number of steps.", messages


if __name__ == "__main__":
    print("Agent ready. Type 'quit' to exit.\n")
    history: list = []
    while True:
        goal = input("You: ").strip()
        if goal.lower() in {"quit", "exit"}:
            break
        answer, history = run_agent(goal, history)
        print(f"\nAgent: {answer}\n")
