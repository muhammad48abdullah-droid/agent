# Pagewise

Ask questions about your own documents and get answers that point to the page they came from.

**Live demo:** https:https://esm999jryysrjw3appbcqtr.streamlit.app/

<!-- Add a screenshot here: ![Pagewise screenshot](screenshot.png) -->

Upload PDFs, text or Markdown files, then chat with them. The agent searches your files, answers only from what it finds, and cites every claim as `(file.pdf, p.4)`. If the answer isn't in your documents, it says so instead of guessing.

## Features

- **Cited answers.** Each citation is shown as a file and page tag, and a Sources panel under every answer shows the exact passages it was built from.
- **Streaming responses.** Answers appear as they are written, with a note about what the agent is searching for.
- **Agentic retrieval.** The model decides what to search for, and searches again with different keywords when the first try falls short.
- **Free to run.** Works with free tiers of Groq and Google Gemini, or fully offline with Ollama.
- **No heavy dependencies.** Retrieval is BM25 keyword search in pure Python. There is no embedding model to download and no vector database.
- **Simple web interface** built with Streamlit, with an optional access code for public demos.

## How it works

```
Upload          Index                   Ask
PDF / TXT / MD  split into pages and    question -> agent calls search_documents
                overlapping chunks      (BM25) -> reads passages -> answers
                -> index.json           with (file, page) citations
```

1. **Index:** each file is split into pages, then into 1,000-character chunks that overlap by 150 characters, and saved to `index.json`.
2. **Search tool:** the agent calls `search_documents` with keywords. Chunks are ranked with BM25.
3. **Agent loop:** the model can search several times, then answers from the retrieved passages only.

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
- Free API tiers have rate limits. Long questions that trigger several searches can hit them.

## Roadmap

- [ ] Evaluation script that measures answer accuracy and citation correctness
- [ ] Optional semantic search (embeddings) and reranking
- [ ] OCR for scanned PDFs
- [ ] Convert `agent.py` to a free provider

## Security

Never commit API keys. Use environment variables or Streamlit Secrets. The `.gitignore` excludes local documents, the search index, and `.env` files.
