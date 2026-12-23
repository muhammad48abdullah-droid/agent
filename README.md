# Pagewise

A research and study agent for your own documents. It plans multi-step jobs, uses tools, takes actions like saving notes, and cites the page behind every claim.

**Live demo:** https://esm999jryysrjw3appbcqtr.streamlit.app/

<!-- Add a screenshot here: ![Pagewise screenshot](screenshot.png) -->

Upload PDFs, text or Markdown files, then ask for what you need: answers, summaries, quizzes, comparisons, or a revision plan. The agent decides which tools to use and in what order, and cites document facts as `(file.pdf, p.4)`. If the answer isn't in your documents, it says so instead of guessing.

## Features

- **Cited answers.** Each citation is shown as a file and page tag, and a Sources panel under every answer shows the exact passages it was built from.
- **Streaming responses.** Answers appear as they are written, with a note about what the agent is searching for.
- **A real tool-using agent.** It plans, then chains tools: it searches, reads whole pages, calculates, looks up background, and saves notes. An **Agent steps** panel under each answer shows exactly what it did.
- **Citation check.** If an answer cites a page the agent never read, the app flags it as unverified.
- **Saved notes.** Quizzes, summaries and plans the agent saves appear in the sidebar and can be downloaded.
- **Free to run.** Works with free tiers of Groq and Google Gemini, or fully offline with Ollama.
- **No heavy dependencies.** Retrieval is BM25 keyword search in pure Python. There is no embedding model to download and no vector database.
- **Simple web interface** built with Streamlit, with an optional access code for public demos.

## How it works

```
Upload          Index                    Ask
PDF / TXT / MD  split into pages and     request -> agent plans -> calls tools in a loop
                chunks -> index.json     (search, read, calculate, save) -> cited answer
```

The agent loop sends your request and the tool descriptions to the model. The model chooses a tool, the app runs it and returns the result, and this repeats (up to 12 steps) until the model has enough to answer.

| Tool | What the agent uses it for |
|---|---|
| `list_documents` | See which files are available and how many pages each has |
| `search_documents` | Find relevant passages with BM25 keyword search |
| `read_page` | Read one full page when snippets aren't enough |
| `calculator` | Safe arithmetic, with no `eval` |
| `wikipedia_lookup` | Background the documents don't cover, always labelled as Wikipedia |
| `save_note` | Save a summary, quiz or plan for you to download |

Retrieval details: chunks are built from whole sentences, words are lightly stemmed so `deliveries` matches `delivery`, and chunks that contain the query's word pairs together get a ranking bonus.

## Run it locally

```bash
git clone https://github.com/YOUR-USERNAME/agent.git
cd agent
pip install -r requirements.txt

export LLM_API_KEY="your-key"       # Windows PowerShell: $env:LLM_API_KEY="your-key"
streamlit run app.py
```

By default the app uses Groq. For another provider, also set `LLM_BASE_URL` and `LLM_MODEL`:

| Provider | Cost | `LLM_BASE_URL` | `LLM_MODEL` example |
|---|---|---|---|
| Groq | Free tier | `https://api.groq.com/openai/v1` | `openai/gpt-oss-120b` |
| Google Gemini | Free tier | `https://generativelanguage.googleapis.com/v1beta/openai/` | a current Gemini Flash model |
| Ollama | Free, runs locally | `http://localhost:11434/v1` | `llama3.1` |

Model names and free-tier limits change often. If you see a "model not found" error, check the provider's current model list.

You can also use the command line instead of the web app:

```bash
mkdir docs        # add your files here
python rag_agent.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app from the repo with `app.py` as the main file.
3. Under **Advanced settings → Secrets**, add:

```toml
LLM_API_KEY = "your-key"
LLM_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = "openai/gpt-oss-120b"
APP_PASSWORD = "choose-an-access-code"   # optional
```

Set `APP_PASSWORD` if you don't want strangers using your API quota. Leave `LLM_API_KEY` out and visitors will be asked for their own key instead.

Uploaded files and the index are stored on temporary disk, so they reset when the app restarts.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit web interface |
| `rag_agent.py` | Indexing, BM25 search, and the agent loop |
| `.streamlit/config.toml` | Dark theme and colors |
| `agent.py` | Minimal standalone agent example. It uses the Anthropic API, which is paid. |
| `n8n-ai-agent.json` | No-code n8n agent workflow. Import it through *Import from file* in n8n. |

## Limitations

- Keyword search matches words, not meaning. A question that uses different wording from the document may need a rephrase. The agent retries with synonyms, which covers most cases.
- Scanned PDFs (images of text) are not supported without OCR.
- Free API tiers have rate limits. Multi-step tasks such as quizzes and plans make several model calls, so they can hit them. Wait a minute and retry.
- The document library and saved notes are stored on the app's disk and shared by every visitor. For a public demo, use `APP_PASSWORD`, or run your own copy for private documents.
- `wikipedia_lookup` needs internet access from wherever the app runs.

## Roadmap

- [ ] Evaluation script that measures answer accuracy and citation correctness
- [ ] Optional semantic search (embeddings) and reranking
- [ ] OCR for scanned PDFs
- [ ] Convert `agent.py` to a free provider

## Security

Never commit API keys. Use environment variables or Streamlit Secrets. The `.gitignore` excludes local documents, the search index, and `.env` files.
