# AI Agents Starter Kit

Three hands-on examples of agentic AI, from a minimal tool-using agent to a document Q&A (RAG) system with citations.

| File | What it is |
|---|---|
| `agent.py` | A minimal agent loop in Python: the model chooses tools (calculator, time, file reader, note saver) and chains them to reach a goal. |
| `rag_agent.py` | Chat with your own documents. PDFs, `.txt` and `.md` files are chunked, embedded locally with ChromaDB, and searched by an agent that answers with `(file, page)` citations. |
| `n8n-ai-agent.json` | A no-code n8n workflow: chat trigger, AI agent, memory, calculator and Wikipedia tools. Import it via *Import from file*. |

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key"      # Windows PowerShell: $env:ANTHROPIC_API_KEY="your-key"
```

## Run the tool-using agent

```bash
python agent.py
```

Try: *"What is 15% of 3,480? Save the result as a note called budget.txt."*

## Run the document Q&A agent

```bash
mkdir docs            # add your PDFs / .txt / .md files here
python rag_agent.py
```

Ask questions about your files. The agent searches, then answers only from what it finds. If the documents don't contain the answer, it says so.

## How the agent loop works

1. Send the goal and tool descriptions to the model.
2. If the model requests a tool, run it and return the result.
3. Repeat until the model answers without requesting a tool (with a step limit as a safety net).

## Roadmap

- [ ] Streamlit web UI with file upload
- [ ] Evaluation script for retrieval and answer accuracy
- [ ] Hybrid search and reranking

## Security note

Never commit your API key. Keep it in an environment variable. The `.gitignore` excludes local databases, notes and `.env` files.
